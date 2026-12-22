"""
replay.py -- replay the real-traffic trace through vLLM and measure TTFT.

Each request of the trace (ShareGPT turns on BurstGPT timing, ``realtrace.py``)
is submitted to a vLLM ``AsyncLLM`` at its arrival time. A turn's prompt is the
conversation so far (earlier prompts and the token ids vLLM actually generated
as replies) plus the turn's new tokens, so vLLM's prefix cache and the offload
tier see real multi-turn reuse. Replies have the trace's length
(``min_tokens = max_tokens``, EOS ignored). Prompts are random token ids, as in
the Transformers engine's replay: latency does not depend on content.

TTFT is wall-clock time from submission to the first generated token, so it
includes vLLM's queueing and batching. One configuration per process:

    python -m src.vllm_ext.replay --config cost-aware --seed 0 --out results/vllm/run.json

Configurations (``CONFIGS``): ``gpu-only`` (vLLM's prefix cache, no offload),
``offload-lru``, ``offload-arc`` (vLLM's built-in policies), ``offload-fifo``
and ``cost-aware`` (ours, ``policy.py``), ``adaptive`` and its variants (our host
tier, ``spec.py``). ``GPU_POLICY`` adds a GPU-tier policy (``gpu_policy.py``):
``base-fifo`` and ``base-mtds`` are the proposal's baselines on both tiers,
``mtkv-ca`` is our engine on both tiers. See docs/VLLM.md.

Besides TTFT the summary reports end-to-end latency, output throughput
(generated tokens per second of wall time) and, when NVML is available, the
mean GPU utilization sampled every 0.5 s.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.realtrace import ReplayConfig, build_replay_trace

POLICY_MODULE = "src.vllm_ext.policy"
SPEC_MODULE = "src.vllm_ext.spec"

# name -> kv_connector_extra_config overrides (None = no offloading connector)
CONFIGS: Dict[str, Optional[Dict[str, Any]]] = {
    "gpu-only": None,
    "offload-lru": {"eviction_policy": "lru"},
    "offload-arc": {"eviction_policy": "arc"},
    "offload-fifo": {"eviction_policy": "FIFOPolicy", "cache_policy_module_path": POLICY_MODULE},
    "cost-aware": {"eviction_policy": "CostAwarePolicy", "cache_policy_module_path": POLICY_MODULE},
    # Stage 2 (spec.py): the engine chooses full / int8 / no store per block, and its own victims.
    "adaptive": {"spec_name": "AdaptiveOffloadingSpec", "spec_module_path": SPEC_MODULE, "tier_mode": "adaptive"},
    # Ablations of stage 2: always full precision (our eviction, our worker), always int8.
    "adaptive-full": {"spec_name": "AdaptiveOffloadingSpec", "spec_module_path": SPEC_MODULE, "tier_mode": "full"},
    "adaptive-int8": {"spec_name": "AdaptiveOffloadingSpec", "spec_module_path": SPEC_MODULE, "tier_mode": "int8"},
    # Knee sweep (21 Dec): the default knee 0.5 keeps the first ~58 % of the host at full precision.
    "adaptive-k0": {"spec_name": "AdaptiveOffloadingSpec", "spec_module_path": SPEC_MODULE, "tier_mode": "adaptive",
                    "host_price_knee": 0.0},
    "adaptive-k25": {"spec_name": "AdaptiveOffloadingSpec", "spec_module_path": SPEC_MODULE, "tier_mode": "adaptive",
                     "host_price_knee": 0.25},
    # LRU offloading that also logs the KV layout the worker receives (probe.py)
    "probe-layout": {"spec_name": "LayoutProbeSpec", "spec_module_path": "src.vllm_ext.probe"},
    # Both tiers (stage 3 adds the GPU tier, see GPU_POLICY): the proposal's baselines and ours.
    "base-fifo": {"eviction_policy": "FIFOPolicy", "cache_policy_module_path": POLICY_MODULE},
    "base-mtds": {"eviction_policy": "MTDSPolicy", "cache_policy_module_path": POLICY_MODULE},
    "mtkv-ca": {"spec_name": "AdaptiveOffloadingSpec", "spec_module_path": SPEC_MODULE, "tier_mode": "adaptive"},
    # Full precision only, for the exactness check of the GPU policy.
    "mtkv-ca-full": {"spec_name": "AdaptiveOffloadingSpec", "spec_module_path": SPEC_MODULE, "tier_mode": "full"},
}

# name -> GPU-tier policy (gpu_policy.POLICIES); every other configuration keeps vLLM's LRU on the GPU.
GPU_POLICY: Dict[str, str] = {
    "base-fifo": "fifo",
    "base-mtds": "mtds",
    "mtkv-ca": "cost-aware",
    "mtkv-ca-full": "cost-aware",
}


@dataclass
class Setup:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    duration_s: float = 200.0
    warmup_s: float = 60.0
    gpu_pool_mb: float = 1024.0
    cpu_pool_mb: float = 512.0
    block_tokens: int = 16
    max_model_len: int = 16384
    kv_bytes_per_token: Optional[int] = None  # from the model config when None


@dataclass
class RequestRecord:
    request_id: int
    conv: int
    arrival_s: float
    prompt_tokens: int
    ttft_ms: float
    cached_tokens: Optional[int]
    is_reuse: bool
    skipped: bool = False
    output_tokens: int = 0
    e2e_ms: float = float("nan")  # submission to the last token


@dataclass
class RunResult:
    config: str
    seed: int
    setup: Dict[str, Any]
    records: List[RequestRecord] = field(default_factory=list)
    policy_stats: Optional[Dict[str, Any]] = None
    gpu_policy_stats: Optional[Dict[str, Any]] = None
    wall_s: float = 0.0
    gpu_util: List[float] = field(default_factory=list)  # NVML samples, percent

    def summary(self) -> Dict[str, Any]:
        kept = [r for r in self.records if not r.skipped and r.arrival_s >= self.setup["warmup_s"]]
        reuse = [r.ttft_ms for r in kept if r.is_reuse]
        if not reuse:
            return {"n": 0}
        q = sorted(reuse)
        cached = [r.cached_tokens / r.prompt_tokens for r in kept if r.is_reuse and r.cached_tokens is not None]
        done = [r for r in self.records if not r.skipped]
        e2e = [r.e2e_ms for r in kept if r.e2e_ms == r.e2e_ms]
        return {
            "n": len(reuse),
            "reuse_ttft_mean_ms": statistics.fmean(reuse),
            "reuse_ttft_p50_ms": q[len(q) // 2],
            "reuse_ttft_p99_ms": q[min(len(q) - 1, int(0.99 * len(q)))],
            "cached_share": statistics.fmean(cached) if cached else None,
            "skipped": sum(r.skipped for r in self.records),
            "e2e_mean_ms": statistics.fmean(e2e) if e2e else None,
            "throughput_tok_s": sum(r.output_tokens for r in done) / self.wall_s if self.wall_s > 0 else None,
            "gpu_util_mean": statistics.fmean(self.gpu_util) if self.gpu_util else None,
        }


def model_head_dim(model: str) -> int:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model)
    return getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads


def kv_bytes_per_token(model: str) -> int:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model)
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    return 2 * cfg.num_hidden_layers * kv_heads * model_head_dim(model) * 2  # K and V, fp16


def engine_kwargs(config: str, setup: Setup, num_gpu_blocks: Optional[int] = None) -> Dict[str, Any]:
    """Engine arguments for one configuration (shared by the replay and ``check.py``)."""
    from vllm.config import KVTransferConfig

    if num_gpu_blocks is None:
        per_block = (setup.kv_bytes_per_token or kv_bytes_per_token(setup.model)) * setup.block_tokens
        num_gpu_blocks = int(setup.gpu_pool_mb * 2**20 // per_block)
    extra = CONFIGS[config]
    # Read by gpu_policy.install() in vLLM's engine core, which inherits this process's environment.
    os.environ["KVCM_GPU_POLICY"] = GPU_POLICY.get(config, "lru")
    transfer = None
    if extra is not None and extra.get("spec_module_path") == SPEC_MODULE:
        extra = {**extra, "head_dim": model_head_dim(setup.model)}
    if extra is not None:
        transfer = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": int(setup.cpu_pool_mb * 2**20),
                "block_size": setup.block_tokens,
                "offload_prompt_only": False,
                **extra,
            },
        )
    return dict(
        model=setup.model,
        dtype="float16",
        block_size=setup.block_tokens,
        enable_prefix_caching=True,
        num_gpu_blocks_override=num_gpu_blocks,
        max_model_len=setup.max_model_len,
        gpu_memory_utilization=0.85,
        kv_transfer_config=transfer,
        enforce_eager=True,
    )


def make_engine(config: str, setup: Setup):
    from vllm import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    kwargs = engine_kwargs(config, setup)
    args = AsyncEngineArgs(**kwargs, disable_log_stats=False)
    return AsyncLLM.from_engine_args(args), kwargs["num_gpu_blocks_override"]


async def run(config: str, seed: int, setup: Setup, max_requests: Optional[int] = None) -> RunResult:
    from vllm import SamplingParams

    trace = build_replay_trace(ReplayConfig(duration_s=setup.duration_s, seed=seed))
    requests = trace.requests[:max_requests]
    engine, num_gpu_blocks = make_engine(config, setup)
    result = RunResult(config=config, seed=seed, setup={**setup.__dict__, "num_gpu_blocks": num_gpu_blocks})
    rng = random.Random(seed)
    bt = setup.block_tokens
    history: Dict[int, List[int]] = {}
    last_reply: Dict[int, int] = {}
    pending: Dict[int, asyncio.Task] = {}

    async def one(req, prompt_new: List[int], prev: Optional[asyncio.Task]) -> None:
        if prev is not None:
            await prev  # a user does not send the next turn before the reply has arrived
        tokens = history.setdefault(req.context_id, []) + prompt_new
        is_reuse = len(history[req.context_id]) > 0
        out_len = max(1, req.output_tokens)
        if len(tokens) + out_len > setup.max_model_len:
            result.records.append(RequestRecord(req.request_id, req.context_id, req.time_s, len(tokens),
                                                float("nan"), None, is_reuse, skipped=True))
            return
        params = SamplingParams(max_tokens=out_len, min_tokens=out_len, ignore_eos=True, temperature=0.0)
        start = time.perf_counter()
        ttft = None
        final = None
        async for out in engine.generate({"prompt_token_ids": tokens}, params, request_id=f"r{req.request_id}"):
            if ttft is None and out.outputs and out.outputs[0].token_ids:
                ttft = (time.perf_counter() - start) * 1000.0
            final = out
        if final is None or ttft is None:
            raise RuntimeError(f"request {req.request_id}: vLLM returned no tokens")
        e2e = (time.perf_counter() - start) * 1000.0
        reply = list(final.outputs[0].token_ids)
        history[req.context_id] = tokens + reply
        result.records.append(RequestRecord(req.request_id, req.context_id, req.time_s, len(tokens), ttft,
                                            getattr(final, "num_cached_tokens", None), is_reuse,
                                            output_tokens=len(reply), e2e_ms=e2e))

    sampler = asyncio.create_task(_sample_gpu(result.gpu_util))
    try:
        t0 = time.perf_counter()
        for req in requests:
            if req.context_id not in last_reply:
                n_prompt = (trace.initial_blocks[req.context_id] + req.new_blocks) * bt
            else:
                n_prompt = max(1, req.new_blocks * bt - last_reply[req.context_id])
            last_reply[req.context_id] = req.output_tokens
            prompt_new = [rng.randrange(1000, 100000) for _ in range(n_prompt)]
            delay = req.time_s - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            pending[req.context_id] = asyncio.create_task(one(req, prompt_new, pending.get(req.context_id)))
        await asyncio.gather(*pending.values())
        result.wall_s = time.perf_counter() - t0
        stats_path = os.environ.get("KVCM_STATS")
        if stats_path and os.path.exists(stats_path):
            with open(stats_path) as fh:
                result.policy_stats = json.load(fh)
        gpu_stats = os.environ.get("KVCM_GPU_STATS")
        if gpu_stats and os.path.exists(gpu_stats):
            with open(gpu_stats) as fh:
                result.gpu_policy_stats = json.load(fh)
    finally:  # also when a request fails, so a caller that retries gets a clean process
        sampler.cancel()
        engine.shutdown()
    result.records.sort(key=lambda r: r.request_id)
    return result


async def _sample_gpu(out: List[float], period_s: float = 0.5) -> None:
    """Append GPU utilization (percent, NVML) every ``period_s`` until cancelled; nothing without NVML."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        return
    while True:
        out.append(float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu))
        await asyncio.sleep(period_s)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True, choices=sorted(CONFIGS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default=Setup.model)
    p.add_argument("--duration", type=float, default=Setup.duration_s)
    p.add_argument("--gpu-pool-mb", type=float, default=Setup.gpu_pool_mb)
    p.add_argument("--cpu-pool-mb", type=float, default=Setup.cpu_pool_mb)
    p.add_argument("--max-requests", type=int, default=None)
    p.add_argument("--out", required=True, help="JSON file; runs are appended")
    args = p.parse_args(argv)
    setup = Setup(model=args.model, duration_s=args.duration, gpu_pool_mb=args.gpu_pool_mb,
                  cpu_pool_mb=args.cpu_pool_mb)
    res = asyncio.run(run(args.config, args.seed, setup, args.max_requests))
    rows = []
    if os.path.exists(args.out):
        with open(args.out) as fh:
            rows = json.load(fh)
    rows.append({"config": res.config, "seed": res.seed, "setup": res.setup, "summary": res.summary(),
                 "policy_stats": res.policy_stats, "gpu_policy_stats": res.gpu_policy_stats, "wall_s": res.wall_s,
                 "records": [r.__dict__ for r in res.records]})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rows, fh)
    print(json.dumps({"config": res.config, "seed": res.seed, **res.summary()}))


if __name__ == "__main__":
    main()
