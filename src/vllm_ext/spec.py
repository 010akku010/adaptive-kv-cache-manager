"""
spec.py -- stage 2: the decision engine's offload tier inside vLLM (needs vLLM >= 0.34 and CUDA).

``AdaptiveOffloadingSpec`` is an out-of-tree ``OffloadingSpec`` for vLLM's
``OffloadingConnector``. Its scheduler half (``AdaptiveManager``) asks
``tier.OffloadTier`` how to hold each block vLLM offers (full precision, int8,
or not at all) and which blocks to drop; its worker half (``Int8Worker``)
moves the bytes, quantizing on the GPU before a store and dequantizing on the
GPU after a load::

    "kv_connector_extra_config": {
        "spec_name": "AdaptiveOffloadingSpec", "spec_module_path": "src.vllm_ext.spec",
        "cpu_bytes_to_use": ..., "block_size": 16, "head_dim": 64,
        "tier_mode": "adaptive",           # or "full" / "int8" (ablations)
        "host_price_knee": 0.5,            # optional: host memory is free below this utilization
        "host_price_multiplier": 2.0       # optional: the host price's scale (mu_h)
    }

Scope (asserted at start-up): one KV-cache group, one GPU block per offloaded
chunk, fp16 or bf16 KV, every layer the same page size, a single worker. That
is the setting of all our runs (Qwen2.5 on one T4).

Settings from the environment, as for ``policy.py``: ``KVCM_PROFILE`` (the
calibrated serving profile), ``KVCM_STATS`` (a JSON file the manager rewrites
with its counters about once a second).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    DevicePointers,
    LoadStoreSpec,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    TransferResult,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from src.costmodel import MsParams
from src.experiment import HOST_PRICE_KNEE, HOST_PRICE_MULTIPLIER
from src.hardware import load_profile
from src.vllm_ext import gpu_policy
from src.vllm_ext.tier import OffloadTier, PageFormat, Plan

logger = init_logger(__name__)
gpu_policy.install()  # stage 3, if KVCM_GPU_POLICY is set (this module is imported in vLLM's engine core)

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_DTYPES = {"float16": torch.float16, "half": torch.float16, "bfloat16": torch.bfloat16}


# ---------------------------------------------------------------------------
# What travels from the scheduler to the worker
# ---------------------------------------------------------------------------

class SlotSpec(LoadStoreSpec):
    """For each block of a transfer, in vLLM's block order: its host slots (-1 = unused) and form."""

    def __init__(self, plan: Plan):
        self.slots = np.array(plan.slots, dtype=np.int64).reshape(-1, 2)
        self.int8 = np.array(plan.int8, dtype=bool).reshape(-1)

    def __len__(self) -> int:
        return len(self.int8)

    def __repr__(self) -> str:
        return f"SlotSpec(n={len(self)}, int8={int(self.int8.sum())})"


# ---------------------------------------------------------------------------
# Scheduler side
# ---------------------------------------------------------------------------

class _Chain:
    def __init__(self, owner: object, chain: int):
        self.owner, self.chain = owner, chain


class AdaptiveManager(OffloadingManager):
    """vLLM's view of ``OffloadTier``. Single-threaded (the default no-op lock)."""

    def __init__(self, tier: OffloadTier, enable_events: bool = False) -> None:
        self.tier = tier
        self.events: list[OffloadingEvent] | None = [] if enable_events else None
        self._stats_path = os.environ.get("KVCM_STATS")
        # The GPU policy (stage 3) prices a GPU block by how it would come back: a GPU block's
        # hash and its offload key are the same bytes (hash + group id) with one group.
        gpu_policy.register_host_lookup(tier.held_as)

    def _chain(self, req_context: ReqContext) -> int:
        state = req_context.get_state(_Chain)
        if state is None or state.owner is not self:
            state = _Chain(self, self.tier.new_chain())
            req_context.set_state(state)
        return state.chain

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        state = self.tier.lookup(key)
        return {"miss": LookupResult.MISS, "pending": LookupResult.HIT_PENDING, "hit": LookupResult.HIT}[state]

    def get_load_source(self, key: OffloadKey, req_context: ReqContext) -> CacheHitSource:
        return CacheHitSource.HOST

    def prepare_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> LoadStoreSpec:
        plan = self.tier.prepare_load(list(keys), self._chain(req_context), req_context.get_offload_key_position)
        return SlotSpec(plan)

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        self.tier.complete_load(list(keys))

    def prepare_store(self, keys: Collection[OffloadKey], req_context: ReqContext) -> PrepareStoreOutput | None:
        out = self.tier.prepare_store(list(keys), self._chain(req_context), req_context.get_offload_key_position)
        if out is None:
            return None
        if out.evicted and self.events is not None:
            self.events.append(OffloadingEvent(keys=list(out.evicted), medium=Medium.CPU, removed=True))
        return PrepareStoreOutput(keys_to_store=list(out.plan.keys), store_spec=SlotSpec(out.plan),
                                  evicted_keys=list(out.evicted))

    def complete_store(self, keys: Collection[OffloadKey], req_context: ReqContext, success: bool = True) -> None:
        keys = list(keys)
        removed = self.tier.complete_store(keys, success)
        if self.events is not None:
            if success:
                self.events.append(OffloadingEvent(keys=keys, medium=Medium.CPU, removed=False,
                                                   removal_expected=True, req_context=req_context))
            elif removed:
                self.events.append(OffloadingEvent(keys=removed, medium=Medium.CPU, removed=True,
                                                   metadata_only=True))

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        self._chain(req_context)
        return RequestOffloadingContext()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self.write_stats()  # a few dozen numbers: cheap enough to write after every request

    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is None:
            return ()
        events, self.events = self.events, []
        return events

    def reset_cache(self) -> None:
        self.tier.reset()

    def snapshot(self) -> dict[str, Any]:
        t = self.tier
        return {"policy": "AdaptiveOffloadingSpec", "mode": t.mode, "time": time.time(),
                "slots": t.num_slots, "utilization": t.utilization(), "resident": len(t.entries),
                **asdict(t.stats), **{f"table_{k}": v for k, v in asdict(t.table.stats).items()}}

    def write_stats(self) -> None:
        if not self._stats_path:
            return
        tmp = self._stats_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.snapshot(), fh)
        os.replace(tmp, self._stats_path)

    def shutdown(self) -> None:
        self.write_stats()


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------

def quantize_pages(pages: torch.Tensor, fmt: PageFormat, dtype: torch.dtype, out: torch.Tensor) -> None:
    """
    int8-quantize raw KV pages ``[n, page_bytes]`` (int8 view of ``dtype``) into ``out[n, slot_bytes]``:
    ``fmt.values`` int8 values, then one fp16 scale per ``head_dim`` values (symmetric absmax).

    head_dim is the innermost dimension of every vLLM KV layout, so each group is one token's
    vector in one head, whichever way the page orders tokens and heads.
    """
    n = pages.shape[0]
    x = pages.view(dtype).reshape(n, fmt.groups, fmt.head_dim).float()
    scale = (x.abs().amax(dim=2, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.float16)
    q = torch.round(x / scale.float()).clamp_(-127.0, 127.0).to(torch.int8)
    out[:, : fmt.values] = q.reshape(n, fmt.values)
    out[:, fmt.values: fmt.int8_bytes] = scale.reshape(n, fmt.groups).view(torch.int8)


def dequantize_pages(packed: torch.Tensor, fmt: PageFormat, dtype: torch.dtype) -> torch.Tensor:
    """Inverse of ``quantize_pages``: ``packed[n, slot_bytes]`` -> raw pages ``[n, page_bytes]`` (int8 view)."""
    n = packed.shape[0]
    q = packed[:, : fmt.values].reshape(n, fmt.groups, fmt.head_dim).float()
    scale = packed[:, fmt.values: fmt.int8_bytes].contiguous().view(torch.float16).reshape(n, fmt.groups, 1)
    return (q * scale.float()).to(dtype).reshape(n, fmt.values).view(torch.int8)


@dataclass
class _Job:
    start: torch.cuda.Event
    end: torch.cuda.Event
    keepalive: tuple  # tensors the stream still reads or writes
    num_bytes: int


class Int8Worker(OffloadingWorker):
    """
    Moves blocks between the GPU KV cache and host slots. A full-precision page is copied
    in two parts straight to (from) its two slots; an int8 page is quantized into a GPU
    staging buffer and copied to its one slot (copied back to staging and dequantized into
    the page). Every transfer is one batched DMA call plus, for int8, a few small kernels,
    all on the direction's own CUDA stream, ordered after the compute stream.
    """

    def __init__(self, kv_caches: CanonicalKVCaches, fmt: PageFormat, num_slots: int, dtype: torch.dtype) -> None:
        if len(kv_caches.group_data_refs) != 1:
            raise NotImplementedError("AdaptiveOffloadingSpec supports one KV-cache group")
        refs = kv_caches.group_data_refs[0]
        self.fmt, self.dtype, self.num_slots = fmt, dtype, num_slots
        self.gpu: list[torch.Tensor] = []
        for r in refs:
            canon = kv_caches.tensors[r.tensor_idx]
            t = canon.tensor
            if r.page_size_bytes != fmt.page_bytes or canon.page_size_bytes != fmt.page_bytes:
                raise NotImplementedError(f"page size {r.page_size_bytes}/{canon.page_size_bytes} != {fmt.page_bytes}")
            if t.dtype != torch.int8 or t.dim() != 2 or t.stride(1) != 1 or t.stride(0) < fmt.page_bytes:
                raise NotImplementedError(f"unexpected KV tensor {tuple(t.shape)} {t.dtype} {t.stride()}")
            self.gpu.append(t)
        self.layers = len(self.gpu)
        self.device = self.gpu[0].device
        S = fmt.slot_bytes
        self.host = torch.zeros((self.layers, num_slots, S), dtype=torch.int8, pin_memory=PIN_MEMORY)
        self._host_base = self.host.data_ptr()
        self._gpu_base = np.array([t.data_ptr() for t in self.gpu], dtype=np.int64)
        self._gpu_stride = np.array([t.stride(0) for t in self.gpu], dtype=np.int64)
        self._gpu_blocks = min(t.shape[0] for t in self.gpu)
        self._streams = {name: torch.cuda.Stream(device=self.device) for name in ("store", "load", "fast")}
        self._jobs: dict[int, _Job] = {}
        logger.info("Int8Worker: %d layers x %d slots of %d B on the host (%.1f MiB)",
                    self.layers, num_slots, S, self.host.numel() / 2**20)

    # -- addresses -----------------------------------------------------
    def _slot_addr(self, slots: np.ndarray) -> np.ndarray:
        """[layers, len(slots)] host addresses of these slots in every layer."""
        layer_off = np.arange(self.layers, dtype=np.int64)[:, None] * self.num_slots
        return self._host_base + (layer_off + slots.astype(np.int64)[None, :]) * self.fmt.slot_bytes

    def block_ids(self, ptrs: DevicePointers) -> np.ndarray:
        """GPU block ids of a transfer, recovered from the per-layer page pointers (checked on every layer)."""
        if len(ptrs.group_block_counts) != 1:
            raise NotImplementedError("one KV-cache group only")
        n = ptrs.group_block_counts[0]
        p = ptrs.ptrs.astype(np.int64).reshape(self.layers, n)
        off = p - self._gpu_base[:, None]
        ids = off // self._gpu_stride[:, None]
        if (off % self._gpu_stride[:, None]).any() or (ids != ids[0]).any():
            raise RuntimeError("device pointers do not address the same blocks in every layer")
        if n and (ids[0].min() < 0 or ids[0].max() >= self._gpu_blocks):
            raise RuntimeError("device pointers outside the KV cache")
        return ids[0]

    def _gpu_addr(self, ids: np.ndarray) -> np.ndarray:
        return self._gpu_base[:, None] + ids[None, :].astype(np.int64) * self._gpu_stride[:, None]

    # -- transfers -----------------------------------------------------
    def _copy(self, src: list[np.ndarray], dst: list[np.ndarray], size: list[np.ndarray], to_host: bool) -> tuple:
        s = np.concatenate([a.ravel() for a in src]) if src else np.zeros(0, np.int64)
        if s.size == 0:
            return ()
        d = np.concatenate([a.ravel() for a in dst])
        z = np.concatenate([a.ravel() for a in size])
        tensors = tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64)).pin_memory() if PIN_MEMORY
                        else torch.from_numpy(np.ascontiguousarray(a, dtype=np.int64)) for a in (s, d, z))
        ops.swap_blocks_batch(*tensors, is_src_access_order_any=not to_host)
        return tensors

    def submit_store(self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec) -> bool:
        assert isinstance(dst_spec, SlotSpec)
        fmt, S, P = self.fmt, self.fmt.slot_bytes, self.fmt.page_bytes
        ids = self.block_ids(device_ptrs)
        assert len(ids) == len(dst_spec), (len(ids), len(dst_spec))
        full, int8 = ~dst_spec.int8, dst_spec.int8
        stream = self._streams["store"]
        stream.wait_stream(torch.cuda.current_stream(self.device))
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        keep: list = []
        src, dst, size = [], [], []
        with torch.cuda.stream(stream):
            start.record(stream)
            if full.any():
                g = self._gpu_addr(ids[full])
                a, b = dst_spec.slots[full, 0], dst_spec.slots[full, 1]
                src += [g, g + S]
                dst += [self._slot_addr(a), self._slot_addr(b)]
                size += [np.full(g.shape, S, np.int64), np.full(g.shape, P - S, np.int64)]
            if int8.any():
                nc = int(int8.sum())
                idx = torch.as_tensor(ids[int8], device=self.device)
                stage = torch.empty((self.layers, nc, S), dtype=torch.int8, device=self.device)
                # One quantization for all layers: per-layer kernels cost ~12 launches x 24 layers of
                # CPU time on vLLM's critical path (run 8: int8 runs took 10 % longer end to end).
                pages = torch.stack([t.index_select(0, idx)[:, :P] for t in self.gpu])
                quantize_pages(pages.view(self.layers * nc, P), fmt, self.dtype, stage.view(self.layers * nc, S))
                keep.append(pages)
                base = stage.data_ptr()
                rows = np.arange(self.layers * nc, dtype=np.int64).reshape(self.layers, nc)
                src.append(base + rows * S)
                dst.append(self._slot_addr(dst_spec.slots[int8, 0]))
                size.append(np.full((self.layers, nc), S, np.int64))
                keep += [idx, stage]
            keep += list(self._copy(src, dst, size, to_host=True))
            end.record(stream)
        nbytes = int(sum(int(z.sum()) for z in size))
        self._jobs[job_id] = _Job(start, end, tuple(keep), nbytes)
        return True

    def submit_load(self, job_id: int, src_spec: LoadStoreSpec, device_ptrs: DevicePointers,
                    expedited: bool = False) -> bool:
        assert isinstance(src_spec, SlotSpec)
        fmt, S, P = self.fmt, self.fmt.slot_bytes, self.fmt.page_bytes
        ids = self.block_ids(device_ptrs)
        assert len(ids) == len(src_spec), (len(ids), len(src_spec))
        full, int8 = ~src_spec.int8, src_spec.int8
        stream = self._streams["fast" if expedited else "load"]
        stream.wait_stream(torch.cuda.current_stream(self.device))
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        keep: list = []
        src, dst, size = [], [], []
        stage = None
        with torch.cuda.stream(stream):
            start.record(stream)
            if full.any():
                g = self._gpu_addr(ids[full])
                a, b = src_spec.slots[full, 0], src_spec.slots[full, 1]
                src += [self._slot_addr(a), self._slot_addr(b)]
                dst += [g, g + S]
                size += [np.full(g.shape, S, np.int64), np.full(g.shape, P - S, np.int64)]
            if int8.any():
                nc = int(int8.sum())
                stage = torch.empty((self.layers, nc, S), dtype=torch.int8, device=self.device)
                rows = np.arange(self.layers * nc, dtype=np.int64).reshape(self.layers, nc)
                src.append(self._slot_addr(src_spec.slots[int8, 0]))
                dst.append(stage.data_ptr() + rows * S)
                size.append(np.full((self.layers, nc), S, np.int64))
            keep += list(self._copy(src, dst, size, to_host=False))
            if stage is not None:  # after the copy on the same stream
                idx = torch.as_tensor(ids[int8], device=self.device)
                pages = dequantize_pages(stage.view(self.layers * nc, S), fmt, self.dtype).view(self.layers, nc, P)
                for layer, t in enumerate(self.gpu):
                    if t.shape[1] == P:
                        t.index_copy_(0, idx, pages[layer])
                    else:  # padded pages: write the payload only
                        t[:, :P].index_copy_(0, idx, pages[layer])
                keep += [idx, stage, pages]
            end.record(stream)
        nbytes = int(sum(int(z.sum()) for z in size))
        self._jobs[job_id] = _Job(start, end, tuple(keep), nbytes)
        return True

    def get_finished(self) -> list[TransferResult]:
        done = []
        for job_id, job in list(self._jobs.items()):
            if job.end.query():
                done.append(TransferResult(job_id=job_id, success=True, transfer_size=job.num_bytes,
                                           transfer_time=job.start.elapsed_time(job.end) * 1e-3))
                del self._jobs[job_id]
        return done

    def wait(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            job = self._jobs.get(job_id)
            if job is not None:
                job.end.synchronize()

    def shutdown(self) -> None:
        for job in self._jobs.values():
            job.end.synchronize()
        self._jobs.clear()


# ---------------------------------------------------------------------------
# The spec vLLM loads
# ---------------------------------------------------------------------------

class AdaptiveOffloadingSpec(OffloadingSpec):
    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        x = self.extra_config
        if self.blocks_per_chunk != 1:
            raise NotImplementedError("AdaptiveOffloadingSpec needs one GPU block per offloaded chunk")
        if len(config.groups) != 1:
            raise NotImplementedError("AdaptiveOffloadingSpec supports one KV-cache group")
        if config.parallel.world_size != 1:
            raise NotImplementedError("AdaptiveOffloadingSpec supports a single worker")
        cpu_bytes = int(x.get("cpu_bytes_to_use") or 0)
        if cpu_bytes <= 0:
            raise ValueError("cpu_bytes_to_use must be given")
        dtype = _DTYPES.get(str(config.model.dtype).replace("torch.", ""))
        if dtype is None:
            raise NotImplementedError(f"KV dtype {config.model.dtype} (fp16 or bf16 only)")
        self.dtype: torch.dtype = dtype
        layers = len(config.groups[0].layer_names)
        if layers <= 0 or config.worker_kv_bytes_per_block % layers:
            raise ValueError(f"{config.worker_kv_bytes_per_block} B per block over {layers} layers")
        self.fmt = PageFormat(page_bytes=config.worker_kv_bytes_per_block // layers,
                              head_dim=int(x.get("head_dim", 64)), dtype_bytes=2)
        self.num_slots = cpu_bytes // (self.fmt.slot_bytes * layers)
        self.mode = str(x.get("tier_mode", "adaptive"))
        self.knee = float(x.get("host_price_knee", HOST_PRICE_KNEE))
        self.multiplier = float(x.get("host_price_multiplier", HOST_PRICE_MULTIPLIER))
        if not 0.0 <= self.knee < 1.0 or self.multiplier < 0.0:
            raise ValueError(f"host_price_knee {self.knee} must be in [0, 1), multiplier {self.multiplier} >= 0")
        self._manager: AdaptiveManager | None = None
        self._worker: Int8Worker | None = None

    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            profile = load_profile(os.environ.get("KVCM_PROFILE", os.path.join(_REPO, "results", "gpu", "profile.json")))
            params = MsParams(cpu_price_multiplier=self.multiplier, compress_migrate=True,
                              cpu_price_knee=self.knee)
            tier = OffloadTier(self.num_slots, self.fmt, profile, mode=self.mode, params=params,
                               block_tokens=self.tokens_per_block[0])
            self._manager = AdaptiveManager(tier, enable_events=self.kv_events_config.enable_kv_cache_events)
            logger.info("AdaptiveOffloadingSpec: %s mode, knee %.2f, multiplier %.2f, %d host slots of %d B per layer",
                        self.mode, self.knee, self.multiplier, self.num_slots, self.fmt.slot_bytes)
        return self._manager

    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            self._worker = Int8Worker(kv_caches, self.fmt, self.num_slots, self.dtype)
        return self._worker
