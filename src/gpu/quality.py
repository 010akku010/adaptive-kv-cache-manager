"""
quality.py

Measures the accuracy cost of serving reads from int8-compressed KV blocks:
the quantity the simulator cannot model and the Adaptive Weight Tuner's
quality budget stands in for.

Method
------
For each text window of ``context + eval`` tokens:

1. Prefill the ``context`` tokens; cut the cache into 16-token blocks.
2. Replace a fraction ``f`` of those blocks by ``dequantize(quantize(block))``
   -- exactly what a read of a compressed block returns in the engine. Which
   blocks: ``oldest`` (the start of the context, which cold-first policies
   compress first) or ``random``.
3. Score the next ``eval`` tokens teacher-forced on that cache and compare
   with the uncompressed cache (f = 0) on the same window:

   * perplexity and its relative change,
   * top-1 agreement: share of positions where the predicted next token is
     unchanged,
   * mean KL divergence of the next-token distributions (nats).

The result maps a compressed-read share (what the simulator reports as
``compressed_read_ratio``) to a measured quality loss, so a quality budget
can be chosen from data, e.g. "the largest share with < 1 % perplexity change".

Usage (on the GPU)::

    python -m src.gpu.quality --model Qwen/Qwen2.5-0.5B-Instruct --text-file data/wikitext2_test.txt \\
        --out results/quality_int8.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from src.gpu.kv_quant import dequantize_block, quantize_block

DEFAULT_FRACTIONS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


@dataclass
class QualityPoint:
    fraction: float
    perplexity: float
    ppl_change_pct: float
    top1_agreement: float
    mean_kl: float
    windows: int


def _cache_with(layers_kv: List[tuple], hf_config: Any) -> Any:
    from transformers import DynamicCache

    cache = DynamicCache(config=hf_config)
    for i, (k, v) in enumerate(layers_kv):
        cache.update(k, v, i)
    return cache


@torch.no_grad()
def compressed_cache_logits(
    model: Any,
    context_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    fraction: float,
    block_tokens: int = 16,
    which: str = "oldest",
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """Logits for ``eval_ids`` when ``fraction`` of the context's KV blocks went through int8."""
    base = model(input_ids=context_ids, use_cache=True).past_key_values
    k = torch.stack([layer.keys[0] for layer in base.layers])  # [L, H, S, D]
    v = torch.stack([layer.values[0] for layer in base.layers])
    n_blocks = k.shape[2] // block_tokens
    n_comp = round(fraction * n_blocks)
    if which == "oldest":
        chosen = list(range(n_comp))
    elif which == "random":
        chosen = (rng or random.Random(0)).sample(range(n_blocks), n_comp)
    else:
        raise ValueError(f"unknown block selection {which!r}")
    k, v = k.clone(), v.clone()
    for b in chosen:
        s = slice(b * block_tokens, (b + 1) * block_tokens)
        rt = dequantize_block(quantize_block(torch.stack((k[:, :, s], v[:, :, s]), dim=1)))
        k[:, :, s], v[:, :, s] = rt[:, 0], rt[:, 1]
    cache = _cache_with([(k[i].unsqueeze(0), v[i].unsqueeze(0)) for i in range(k.shape[0])], model.config)
    return model(input_ids=eval_ids, past_key_values=cache, use_cache=True).logits[0].float()


@torch.no_grad()
def evaluate(
    model: Any,
    token_ids: Sequence[int],
    context_tokens: int = 1024,
    eval_tokens: int = 256,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    max_windows: int = 20,
    which: str = "oldest",
    seed: int = 0,
) -> List[QualityPoint]:
    device = next(model.parameters()).device
    window = context_tokens + eval_tokens + 1
    starts = list(range(0, len(token_ids) - window + 1, window))[:max_windows]
    if not starts:
        raise ValueError(f"need at least {window} tokens of text, got {len(token_ids)}")

    nll = {f: 0.0 for f in fractions}
    agree = {f: 0 for f in fractions}
    kl = {f: 0.0 for f in fractions}
    count = 0
    rng = random.Random(seed)
    for s in starts:
        ids = torch.tensor(token_ids[s:s + window], device=device).unsqueeze(0)
        ctx, evl, target = ids[:, :context_tokens], ids[:, context_tokens:-1], ids[0, context_tokens + 1:]
        ref = compressed_cache_logits(model, ctx, evl, 0.0)
        ref_logp = F.log_softmax(ref, dim=-1)
        for f in fractions:
            logits = ref if f == 0.0 else compressed_cache_logits(model, ctx, evl, f, which=which, rng=rng)
            logp = F.log_softmax(logits, dim=-1)
            nll[f] += float(F.nll_loss(logp, target, reduction="sum"))
            agree[f] += int((logits.argmax(-1) == ref.argmax(-1)).sum())
            kl[f] += float(F.kl_div(logp, ref_logp, log_target=True, reduction="sum"))
        count += target.numel()

    base_ppl = math.exp(nll[0.0] / count) if 0.0 in nll else None
    out = []
    for f in fractions:
        ppl = math.exp(nll[f] / count)
        out.append(QualityPoint(  # unrounded: small effects are the point of this measurement
            fraction=f,
            perplexity=ppl,
            ppl_change_pct=100.0 * (ppl / base_ppl - 1.0) if base_ppl else float("nan"),
            top1_agreement=agree[f] / count,
            mean_kl=max(0.0, kl[f] / count),  # float error can push an exact 0 slightly negative
            windows=len(starts),
        ))
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    from transformers import AutoTokenizer

    from src.gpu.engine import load_model

    p = argparse.ArgumentParser(description="Accuracy cost of int8-compressed KV blocks.")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--text-file", required=True, help="UTF-8 text to score (e.g. the WikiText-2 test split)")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--eval", dest="eval_tokens", type=int, default=256)
    p.add_argument("--windows", type=int, default=20)
    p.add_argument("--which", default="oldest", choices=["oldest", "random"])
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        print("WARNING: no CUDA device; these are CPU numbers, not GPU numbers.")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, args.dtype)
    dtype = next(model.parameters()).dtype
    with open(args.text_file, encoding="utf-8") as fh:
        ids = tok(fh.read())["input_ids"]
    points = evaluate(model, ids, args.context, args.eval_tokens, max_windows=args.windows, which=args.which)
    print(f"{'compressed':>10} {'perplexity':>11} {'change %':>9} {'top-1 agree':>12} {'mean KL':>9}")
    for q in points:
        print(f"{q.fraction:>10.2f} {q.perplexity:>11.3f} {q.ppl_change_pct:>+9.3f} "
              f"{q.top1_agreement:>12.4f} {q.mean_kl:>9.5f}")
    if args.out:
        result: Dict[str, Any] = {"model": args.model, "dtype": str(dtype), "which": args.which,
                                  "context_tokens": args.context, "eval_tokens": args.eval_tokens,
                                  "points": [asdict(q) for q in points]}
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
