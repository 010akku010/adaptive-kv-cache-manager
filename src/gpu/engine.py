"""
engine.py

``TieredKVEngine``: multi-turn LLM serving on a real Hugging Face model with a
tiered (GPU / host / int8-compressed) KV cache managed by any of the
project's policies -- the real-hardware counterpart of ``eventsim.py``.

What a request does (same steps as the simulator, on real tensors)
------------------------------------------------------------------
1. Run the policy (the simulator's periodic tick), then pin the
   conversation's KV blocks so nothing moves them mid-request.
2. Read every block of the conversation in order:

   * GPU      -> hit (int8 blocks are dequantized)
   * host     -> make GPU room, copy it back over PCIe (measured)
   * evicted  -> recompute it *exactly*: run its tokens through the model
                 on top of the blocks before it (consecutive evicted blocks
                 are recomputed in one forward pass)

3. Prefill the new prompt on top of the reassembled cache and produce the
   first reply token. **TTFT is the measured wall-clock time of steps 2-3.**
4. Extend the context by the reply, cut every newly completed 16-token span
   into a block, and register it on the GPU (making room through the
   policy first, forced LRU eviction as a last resort -- as in the simulator).

Platform rules shared with the simulator (so policies get the same help):
forced LRU eviction when a policy frees too little, host-tier LRU cleanup
above 90 % full, served-but-not-cached when even that fails (OOM).

Simplifications (state these in the report)
-------------------------------------------
* Requests run one at a time, ordered by the trace's own clock. The policies
  see trace time (so recency means what it means in the simulator); latencies
  are measured in wall-clock time. No batching: the reported ``capacity_rps``
  adds up each request's measured TTFT work and is not a batched throughput.
* Only the first reply token is generated autoregressively; the rest of the
  reply joins the context in one teacher-forced forward pass
  (``reply_tokens``), because decode speed does not depend on the cache
  policy and generating every token would make trace replays take hours.
* The memory pools are budgets for the *persistent* KV blocks; the transient
  working copy used for one request is outside them.
* No load-vs-recompute choice for host blocks (the simulator's
  ``selective_load``); host blocks are always copied back.

Usage (on a GPU; see docs/GPU_GUIDE.md)::

    python -m src.gpu.engine --model Qwen/Qwen2.5-0.5B-Instruct --workload real \\
        --policies "LRU+offload,Ours-ms+tuner b=0.2" --duration 200 --out results/gpu_real.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Hashable, List, Optional, Sequence

import torch

from src.clock import ManualClock
from src.gpu.kv_quant import compression_savings
from src.gpu.tensor_store import TensorPlacementManager
from src.hardware import DEFAULT_PROFILE, ModelProfile, ServingProfile
from src.memory_tracker import MemoryTracker
from src.metadata_collector import KVBlock, MetadataCollector, Tier
from src.metrics import SimMetrics
from src.placement import offloaded_mb
from src.policies import PolicyContext, PolicySpec
from src.signals import Signals
from src.trace import Trace


@dataclass(frozen=True)
class EngineConfig:
    block_tokens: int = 16
    gpu_pool_mb: float = 1024.0
    cpu_pool_mb: float = 4096.0
    warmup_s: float = 60.0  # trace time excluded from the metrics
    cpu_high_watermark: float = 0.90
    cpu_low_watermark: float = 0.80
    # Longest run of tokens fed to the model in one forward pass. Longer inputs
    # are prefilled in chunks (as vLLM's chunked prefill does), which bounds the
    # attention memory of a long first turn; 0 = never chunk.
    prefill_chunk_tokens: int = 2048


def model_profile_from_config(hf_config: Any, dtype: torch.dtype) -> ModelProfile:
    """Read the KV-relevant architecture numbers from a Hugging Face config."""
    heads = hf_config.num_attention_heads
    head_dim = getattr(hf_config, "head_dim", None) or hf_config.hidden_size // heads
    return ModelProfile(
        name=getattr(hf_config, "_name_or_path", "") or hf_config.model_type,
        num_layers=hf_config.num_hidden_layers,
        num_kv_heads=getattr(hf_config, "num_key_value_heads", None) or heads,
        head_dim=head_dim,
        dtype_bytes=torch.empty((), dtype=dtype).element_size(),
    )


@dataclass
class TurnResult:
    ttft_ms: float
    first_token: int
    gpu_hits: int = 0
    host_hits: int = 0
    recomputed: int = 0
    new_blocks: int = 0


@dataclass
class _Conversation:
    tokens: List[int] = field(default_factory=list)
    block_ids: List[str] = field(default_factory=list)
    context_id: Optional[Hashable] = None


class TieredKVEngine:
    """Serves multi-turn conversations with a policy-managed, tiered KV cache."""

    def __init__(
        self,
        model: Any,
        policy_spec: PolicySpec,
        config: Optional[EngineConfig] = None,
        profile: Optional[ServingProfile] = None,
    ) -> None:
        self.model = model.eval()
        self.config = config or EngineConfig()
        param = next(model.parameters())
        self.device, self.dtype = param.device, param.dtype
        self.hf_config = model.config

        model_profile = model_profile_from_config(model.config, self.dtype)
        bt = self.config.block_tokens
        probe = torch.randn(
            model_profile.num_layers, 2, model_profile.num_kv_heads, bt, model_profile.head_dim,
            dtype=self.dtype,
        )
        # The cost model and the bookkeeping use this model's real block size and the
        # quantizer's real saving (speeds come from ``profile``, ideally calibrated).
        self.profile = replace(
            profile or DEFAULT_PROFILE, model=model_profile, compression_savings=compression_savings(probe)
        )
        self.block_mb = self.profile.block_size_mb(bt)

        self.clock = ManualClock(0.0)
        self.collector = MetadataCollector(clock=self.clock)
        self.tracker = MemoryTracker(self.config.gpu_pool_mb, self.config.cpu_pool_mb)
        self.placement = TensorPlacementManager(self.collector, self.tracker, device=self.device)
        self.metrics = SimMetrics()
        self.signals = Signals()
        self.policy_name = policy_spec.name
        self._requests_seen = 0
        self._block_seq = 0
        self._convs: Dict[Hashable, _Conversation] = {}
        self.policy = policy_spec.build(
            PolicyContext(
                collector=self.collector,
                tracker=self.tracker,
                placement=self.placement,
                clock=self.clock,
                block_mb=self.block_mb,
                requests_seen=lambda: self._requests_seen,
                signals=self.signals,
                profile=self.profile,
                block_tokens=bt,
            )
        )

    # ------------------------------------------------------------------
    # Cache <-> block conversion  (block layout: [L, 2, H, T, D])
    # ------------------------------------------------------------------

    def _cache_from(self, chunks: Sequence[torch.Tensor]) -> Any:
        from transformers import DynamicCache

        cache = DynamicCache(config=self.hf_config)
        if chunks:
            full = torch.cat(list(chunks), dim=3)  # [L, 2, H, S, D]
            for layer in range(full.shape[0]):
                cache.update(full[layer, 0].unsqueeze(0), full[layer, 1].unsqueeze(0), layer)
        return cache

    @staticmethod
    def _blocks_from(cache: Any, start: int, end: int, bt: int) -> List[torch.Tensor]:
        """Cut cache positions [start, end) into independent (cloned) blocks."""
        k = torch.stack([layer.keys[0] for layer in cache.layers])  # [L, H, S, D]
        v = torch.stack([layer.values[0] for layer in cache.layers])
        return [
            torch.stack((k[:, :, s:s + bt], v[:, :, s:s + bt]), dim=1).contiguous().clone()
            for s in range(start, end, bt)
        ]

    def _forward(self, ids: Sequence[int], cache: Any) -> torch.Tensor:
        """
        Run ``ids`` through the model on top of ``cache`` (which it extends) and
        return the logits of the last position only. A server needs no other
        logits, and computing them for a long prompt costs gigabytes (vocabulary
        x prompt length). Inputs longer than ``prefill_chunk_tokens`` are fed in
        chunks.
        """
        step = self.config.prefill_chunk_tokens or len(ids)
        logits = None
        for s in range(0, len(ids), step):
            chunk = torch.tensor([list(ids[s:s + step])], device=self.device)
            logits = self.model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        assert logits is not None, "empty input"
        return logits[0, -1]

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------
    # Serving
    # ------------------------------------------------------------------

    @torch.no_grad()
    def serve(
        self,
        conv_id: Hashable,
        prompt_ids: Sequence[int],
        now: Optional[float] = None,
        reply_tokens: int = 1,
        reply_ids: Optional[Sequence[int]] = None,
    ) -> TurnResult:
        """
        Serve one turn: ``prompt_ids`` appended to conversation ``conv_id``.

        The first reply token is generated (greedy). The reply that joins the
        context is that token followed by ``reply_ids`` if given, else by
        ``reply_tokens - 1`` repeats of it (used by trace replay, where only
        lengths are known).
        """
        if now is not None:
            self.clock.set(now)
        self.metrics.measuring = self.clock.now() >= self.config.warmup_s
        self._requests_seen += 1
        self.signals.record_request()
        self._run_policy()
        self.metrics.sample_gpu_util(self.tracker.gpu_pressure())

        conv = self._convs.setdefault(conv_id, _Conversation(context_id=conv_id))
        is_reuse = bool(conv.tokens)
        bt = self.config.block_tokens
        result = TurnResult(ttft_ms=0.0, first_token=-1)
        pinned = list(conv.block_ids)
        for bid in pinned:
            self.collector.get(bid).pin_count += 1

        try:
            self._sync()
            start = time.perf_counter()
            chunks = self._gather(conv, result)
            tail = conv.tokens[len(conv.block_ids) * bt:]
            cache = self._cache_from(chunks)
            first = int(self._forward(list(tail) + list(prompt_ids), cache).argmax())
            self._sync()
            result.ttft_ms = (time.perf_counter() - start) * 1000.0
            result.first_token = first

            reply = [first] + (list(reply_ids) if reply_ids is not None else [first] * max(0, reply_tokens - 1))
            if len(reply) > 1:  # the reply joins the context (all but its last token are fed)
                self._forward(reply[:-1], cache)
            conv.tokens += list(prompt_ids) + reply

            cached = cache.get_seq_length()
            done = len(conv.block_ids) * bt
            for tensor in self._blocks_from(cache, done, (cached // bt) * bt, bt):
                self._new_block(conv, tensor, pinned)
                result.new_blocks += 1
        finally:
            for bid in pinned:
                self.collector.get(bid).pin_count -= 1

        self.metrics.record_request(result.ttft_ms, is_reuse)
        return result

    def _gather(self, conv: _Conversation, result: TurnResult) -> List[torch.Tensor]:
        """Full-precision KV of every block of ``conv``, in order (recomputing evicted runs)."""
        now = self.clock.now()
        chunks: List[torch.Tensor] = []
        i = 0
        while i < len(conv.block_ids):
            block = self.collector.get(conv.block_ids[i])
            if block.location == Tier.EVICTED:
                j = i
                while j < len(conv.block_ids) and self.collector.get(conv.block_ids[j]).location == Tier.EVICTED:
                    j += 1
                for k in range(i, j):
                    self.signals.record_block_read(conv.block_ids[k], now)
                chunks += self._recompute(conv, i, j, chunks)
                result.recomputed += j - i
                i = j
                continue

            self.signals.record_reuse_gap(now - block.last_access)
            self.signals.record_block_read(block.block_id, now)
            self.collector.record_access(block.block_id)
            if block.location == Tier.GPU:
                self.metrics.record_gpu_hit(block.compressed)
                self.signals.record_gpu_hit(block.compressed)
                chunks.append(self._read_resident(block.block_id))
                result.gpu_hits += 1
            else:  # host
                compressed, size = block.compressed, block.size_mb
                h2d_before = len(self.placement.timings_ms["h2d"])
                if self._ensure_room(size):
                    self.placement.promote(block.block_id)
                    chunks.append(self._read_resident(block.block_id))
                else:
                    self._record_oom()
                    chunks.append(self.placement.read_through(block.block_id))
                xfer_ms = sum(self.placement.timings_ms["h2d"][h2d_before:])
                self.metrics.record_cpu_hit(size, xfer_ms, 0.0, compressed)
                self.signals.record_cpu_hit(0.0, compressed)
                result.host_hits += 1
            i += 1
        return chunks

    def _read_resident(self, block_id: str) -> torch.Tensor:
        data = self.placement.read(block_id)
        if data is None:
            raise RuntimeError(f"block {block_id} should be GPU-resident here")
        return data

    def _recompute(self, conv: _Conversation, i: int, j: int, prefix: List[torch.Tensor]) -> List[torch.Tensor]:
        """Recompute blocks [i, j) exactly, on top of the already-gathered prefix."""
        bt = self.config.block_tokens
        cache = self._cache_from(prefix)
        self._sync()
        start = time.perf_counter()
        self._forward(conv.tokens[i * bt:j * bt], cache)
        self._sync()
        per_block_ms = (time.perf_counter() - start) * 1000.0 / (j - i)
        blocks = self._blocks_from(cache, i * bt, j * bt, bt)
        for k, tensor in zip(range(i, j), blocks):
            block = self.collector.get(conv.block_ids[k])
            self.signals.record_reuse_gap(self.clock.now() - block.last_access)
            self.collector.record_access(block.block_id)
            self._reset(block)
            if self._ensure_room(block.size_mb):
                self.tracker.move_block(block, Tier.GPU)
                self.placement.put(block.block_id, tensor)
            else:
                self._record_oom()
            self.metrics.record_recompute(per_block_ms)
            self.signals.record_recompute()
        return blocks

    def _new_block(self, conv: _Conversation, tensor: torch.Tensor, pins: List[str]) -> None:
        bid = f"b{self._block_seq:07d}"
        self._block_seq += 1
        block = self.collector.register_block(bid, size_mb=self.block_mb, location=Tier.EVICTED)
        block.context_id = conv.context_id
        self._reset(block)
        conv.block_ids.append(bid)
        block.pin_count += 1  # protect the request's own new blocks while it allocates the rest
        pins.append(bid)
        if self._ensure_room(block.size_mb):
            self.tracker.move_block(block, Tier.GPU)
            self.placement.put(bid, tensor)
        else:
            self._record_oom()

    def _reset(self, block: KVBlock) -> None:
        """Pristine full-size, uncompressed state (as the simulator's ``_reset_block``)."""
        block.size_mb = self.block_mb
        block.compressed = False
        block.compression_benefit_mb = self.block_mb * self.profile.compression_savings
        block.migration_cost_ms = self.profile.transfer_ms(self.block_mb)

    # ------------------------------------------------------------------
    # Memory management (same rules as eventsim.py)
    # ------------------------------------------------------------------

    def _record_oom(self) -> None:
        self.metrics.record_oom()
        self.signals.record_oom()

    def _ensure_room(self, size_mb: float) -> bool:
        if self.tracker.can_fit(Tier.GPU, size_mb):
            return True
        self._run_policy()
        if self.tracker.can_fit(Tier.GPU, size_mb):
            return True
        victims = sorted(
            (b for b in self.collector.blocks_in_tier(Tier.GPU) if not b.pinned),
            key=lambda b: (b.last_access, b.block_id),
        )
        for block in victims:
            if self.tracker.can_fit(Tier.GPU, size_mb):
                break
            self.placement.apply(block.block_id, "EVICT")
            self.metrics.record_forced_eviction()
            self.signals.record_forced_eviction()
        return self.tracker.can_fit(Tier.GPU, size_mb)

    def _run_policy(self) -> None:
        now = self.clock.now()
        for result in self.policy.relieve():
            self.signals.record_action(result.block_id, result.executed_action, now)
            d2h = self.placement.timings_ms["d2h"]
            moved_mb = offloaded_mb(self.collector, result)
            transfer_ms = d2h[-1] if moved_mb and d2h else 0.0
            self.metrics.record_action(result, transfer_ms, moved_mb)
        cfg = self.config
        if self.tracker.cpu.utilization < cfg.cpu_high_watermark:
            return
        victims = sorted(
            (b for b in self.collector.blocks_in_tier(Tier.CPU) if not b.pinned),
            key=lambda b: (b.last_access, b.block_id),
        )
        for block in victims:
            if self.tracker.cpu.utilization <= cfg.cpu_low_watermark:
                break
            self.placement.apply(block.block_id, "EVICT")
            self.metrics.record_cpu_eviction()
            self.signals.record_cpu_eviction()

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        out = self.metrics.summary()
        for op, values in self.placement.timings_ms.items():
            out[f"measured_{op}_ms_mean"] = round(sum(values) / len(values), 4) if values else 0.0
            out[f"measured_{op}_count"] = len(values)
        for direction, n in self.placement.bytes_moved.items():
            out[f"measured_{direction}_mb"] = round(n / 1e6, 2)
        out["block_mb"] = round(self.block_mb, 4)
        out["measured_compression_savings"] = round(self.profile.compression_savings, 4)
        out["consistency_problems"] = len(self.placement.check_consistency())
        return out


# ---------------------------------------------------------------------------
# Trace replay
# ---------------------------------------------------------------------------

def replay(engine: TieredKVEngine, trace: Trace, seed: int = 0, max_requests: Optional[int] = None) -> Dict[str, Any]:
    """
    Replay a simulator trace (synthetic or real) on the engine.

    Traces carry token *counts*, not text, so prompts are random token ids of
    the right length (latency does not depend on content). A first turn sends
    the conversation's initial context; a later turn sends the trace's growth
    minus the reply already in the context.
    """
    rng = random.Random(seed)
    vocab = engine.hf_config.vocab_size
    bt = engine.config.block_tokens
    last_reply: Dict[int, int] = {}
    requests = trace.requests[:max_requests]
    end = requests[-1].time_s if max_requests is not None and requests else trace.config.duration_s
    engine.metrics.window_s = max(0.0, end - engine.config.warmup_s)
    for req in requests:
        if req.context_id not in last_reply:
            n_prompt = (trace.initial_blocks[req.context_id] + req.new_blocks) * bt
        else:
            n_prompt = max(1, req.new_blocks * bt - last_reply[req.context_id])
        prompt = [rng.randrange(vocab) for _ in range(n_prompt)]
        engine.serve(req.context_id, prompt, now=req.time_s, reply_tokens=req.output_tokens)
        last_reply[req.context_id] = req.output_tokens
    return engine.summary()


def load_model(name: str, dtype: str = "float16") -> Any:
    """
    Load a Hugging Face causal LM onto the GPU in ``dtype`` (float32 on CPU,
    where half precision is slow or unsupported).
    """
    from transformers import AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = getattr(torch, dtype) if device.type == "cuda" else torch.float32
    model: Any = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype)
    return model.to(device).eval()


def main(argv: Optional[Sequence[str]] = None) -> None:
    from src.experiment import ALL_WORKLOADS, build_trace, extra_policy_specs, full_policy_specs
    from src.hardware import load_profile

    p = argparse.ArgumentParser(description="Replay a trace on a real model with a tiered, policy-managed KV cache.")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--workload", default="real", choices=sorted(ALL_WORKLOADS))
    p.add_argument("--policies", default="LRU+offload,Ladder 0.25,Ours-ms,Ours-ms+tuner b=0.2",
                   help="comma list of policy names from the full evaluation")
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--first-seed", type=int, default=0, help="seeds first-seed .. first-seed+seeds-1")
    p.add_argument("--prefill-chunk", type=int, default=2048, help="longest forward pass in tokens (0 = no chunking)")
    p.add_argument("--duration", type=float, default=200.0, help="trace duration (s)")
    p.add_argument("--gpu-pool-mb", type=float, default=1024.0)
    p.add_argument("--cpu-pool-mb", type=float, default=512.0, help="default = the host-starved regime")
    p.add_argument("--profile-file", default=None, help="calibrated profile from src.gpu.calibrate")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--warmup", type=float, default=60.0, help="trace seconds excluded from the metrics")
    p.add_argument("--max-requests", type=int, default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        print("WARNING: no CUDA device; these are CPU numbers, not GPU numbers.")

    model = load_model(args.model, args.dtype)
    device = next(model.parameters()).device.type
    profile = load_profile(args.profile_file) if args.profile_file else None
    specs = {s.name: s for s in full_policy_specs() + extra_policy_specs()}
    wanted = [n.strip() for n in args.policies.split(",")]
    unknown = [n for n in wanted if n not in specs]
    if unknown:
        p.error(f"unknown policies {unknown}; choose from {sorted(specs)}")

    config = EngineConfig(gpu_pool_mb=args.gpu_pool_mb, cpu_pool_mb=args.cpu_pool_mb, warmup_s=args.warmup,
                          prefill_chunk_tokens=args.prefill_chunk)
    regime = f"gpu-{torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}"
    rows = []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        trace = build_trace(replace(ALL_WORKLOADS[args.workload].with_seed(seed), duration_s=args.duration))
        for name in wanted:
            engine = TieredKVEngine(model, specs[name], config, profile)
            started = time.time()
            summary = replay(engine, trace, seed=seed, max_requests=args.max_requests)
            if not summary["reuse_requests"]:
                print(f"WARNING: no reuse request after the {args.warmup:g} s warm-up was measured")
            print(f"seed {seed}  {name:<28} reuse TTFT mean {summary['reuse_ttft_mean_ms']:8.1f} ms  "
                  f"GPU hit {summary['gpu_hit_ratio']:.3f}  recompute {summary['recompute_ratio']:.3f}  "
                  f"compressed reads {summary['compressed_read_ratio']:.3f}  ({time.time() - started:.0f} s)")
            rows.append({"regime": regime, "workload": args.workload, "policy": name, "seed": seed,
                         "model": args.model, "summary": summary, "final_state": engine.tracker.snapshot()})
            del engine
            if device == "cuda":
                torch.cuda.empty_cache()
            if args.out:  # after every run, so a crash later keeps what finished
                with open(args.out, "w") as fh:
                    json.dump(rows, fh, indent=2)
    if args.out:
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
