"""
check.py -- does the stage-2 tier give vLLM back the right KV? (end-to-end, needs a GPU)

Several conversations are served one request at a time, greedily, in two rounds.
The GPU pool is small, so by round two every conversation's prefix has left the
GPU and must come back from the CPU tier. Each configuration runs in its own
process and writes the round-two tokens and their log-probabilities:

    python -m src.vllm_ext.check run --config offload-lru   --out results/vllm/check.json
    python -m src.vllm_ext.check run --config adaptive-full --out results/vllm/check.json
    python -m src.vllm_ext.check run --config adaptive-int8 --out results/vllm/check.json
    python -m src.vllm_ext.check compare results/vllm/check.json

``compare`` measures each configuration against vLLM's own CPU offloading
(``offload-lru``): with full-precision blocks our worker must reproduce it
exactly (same bytes back, same tokens); with int8 blocks it reports how many
generated tokens still agree and how much the log-probabilities move. The share
of round-two prompt tokens served from cache shows that the CPU tier was used.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from typing import Any, Dict, List

from src.vllm_ext.replay import CONFIGS, Setup, engine_kwargs

CONVERSATIONS = 8
FIRST_PROMPT = 1024
FOLLOW_UP = 32
GENERATE = 32
GPU_BLOCKS = 200  # 3200 tokens: a third of round one, so prefixes leave the GPU
MAX_MODEL_LEN = 2048
assert MAX_MODEL_LEN <= GPU_BLOCKS * 16


def run(config: str, out: str, model: str, seed: int) -> Dict[str, Any]:
    from vllm import LLM, SamplingParams

    # vLLM refuses to start unless GPU_BLOCKS hold one max-length sequence; conversations stay under 1200 tokens.
    setup = Setup(model=model, cpu_pool_mb=512.0, max_model_len=MAX_MODEL_LEN)
    llm = LLM(**engine_kwargs(config, setup, num_gpu_blocks=GPU_BLOCKS), seed=seed)
    rng = random.Random(seed)
    params = SamplingParams(max_tokens=GENERATE, min_tokens=GENERATE, ignore_eos=True, temperature=0.0, logprobs=0)
    history: List[List[int]] = []
    for _ in range(CONVERSATIONS):  # round one: fill the tiers
        prompt = [rng.randrange(1000, 100000) for _ in range(FIRST_PROMPT)]
        o = llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0]
        history.append(prompt + list(o.outputs[0].token_ids))
    rows = []
    for conv in range(CONVERSATIONS):  # round two: every prefix comes back from the CPU tier
        prompt = history[conv] + [rng.randrange(1000, 100000) for _ in range(FOLLOW_UP)]
        o = llm.generate([{"prompt_token_ids": prompt}], params, use_tqdm=False)[0]
        c = o.outputs[0]
        logprobs = [float(step[tok].logprob) for step, tok in zip(c.logprobs, c.token_ids)]
        rows.append({"conv": conv, "prompt_tokens": len(prompt), "cached_tokens": o.num_cached_tokens,
                     "tokens": list(c.token_ids), "logprobs": logprobs})
    result = {"config": config, "seed": seed, "model": model, "rows": rows}
    stats = os.environ.get("KVCM_STATS")
    if stats and os.path.exists(stats):
        with open(stats) as fh:
            result["tier_stats"] = json.load(fh)
    data = []
    if os.path.exists(out):
        with open(out) as fh:
            data = json.load(fh)
    data = [d for d in data if not (d["config"] == config and d["seed"] == seed)] + [result]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(data, fh)
    return result


def compare(path: str, reference: str = "offload-lru") -> List[Dict[str, Any]]:
    with open(path) as fh:
        data = json.load(fh)
    refs = {d["seed"]: d for d in data if d["config"] == reference}
    report = []
    for d in data:
        ref = refs.get(d["seed"])
        if ref is None:
            continue
        same_seq = agree = total = 0
        dlp: List[float] = []
        for a, b in zip(d["rows"], ref["rows"]):
            same_seq += a["tokens"] == b["tokens"]
            # tokens agree up to the first difference (after it the contexts differ)
            k = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), len(a["tokens"]))
            agree += k
            total += len(a["tokens"])
            dlp += [abs(x - y) for x, y in zip(a["logprobs"][:k], b["logprobs"][:k])]
        cached = [r["cached_tokens"] / r["prompt_tokens"] for r in d["rows"] if r["cached_tokens"] is not None]
        report.append({
            "config": d["config"], "seed": d["seed"],
            "identical_replies": f"{same_seq}/{len(d['rows'])}",
            "tokens_before_first_difference": round(agree / max(1, total), 4),
            "mean_abs_logprob_diff": round(statistics.fmean(dlp), 5) if dlp else None,
            "max_abs_logprob_diff": round(max(dlp), 5) if dlp else None,
            "cached_share_round2": round(statistics.fmean(cached), 4) if cached else None,
            "tier": {k: d.get("tier_stats", {}).get(k) for k in ("loaded_full", "loaded_int8", "stored_full",
                                                                   "stored_int8", "evicted")},
        })
    return report


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Check that the stage-2 tier returns the right KV to vLLM.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True, choices=sorted(CONFIGS))
    r.add_argument("--out", required=True)
    r.add_argument("--model", default=Setup.model)
    r.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("path")
    c.add_argument("--reference", default="offload-lru")
    args = p.parse_args(argv)
    if args.cmd == "run":
        res = run(args.config, args.out, args.model, args.seed)
        print(json.dumps({"config": res["config"], "cached": [r["cached_tokens"] for r in res["rows"]],
                          "tier": res.get("tier_stats")}))
    else:
        for row in compare(args.path, args.reference):
            print(json.dumps(row))


if __name__ == "__main__":
    main()
