"""
policy.py -- out-of-tree vLLM ``CachePolicy`` classes (need vLLM >= 0.27).

Loaded by vLLM's ``OffloadingConnector`` with::

    "kv_connector_extra_config": {
        "cpu_bytes_to_use": ..., "block_size": 16,
        "eviction_policy": "CostAwarePolicy",
        "cache_policy_module_path": "src.vllm_ext.policy"
    }

``CostAwarePolicy`` ranks the CPU tier with ``scoring.BlockTable`` (the
millisecond cost model plus prefix awareness). ``FIFOPolicy`` and
``MTDSPolicy`` are the proposal's FIFO and MTDS-style baselines; vLLM's
built-in ``lru`` and ``arc`` are the others. Importing this module in vLLM's
engine core also installs the GPU-tier policy named by ``KVCM_GPU_POLICY``
(``gpu_policy.py``), so a baseline can run on both tiers.

The policy runs in vLLM's engine-core process. Settings come from environment
variables, because vLLM constructs the policy with its capacity only:

* ``KVCM_PROFILE``: serving profile JSON (default: the calibrated T4 profile
  of Qwen2.5-0.5B, ``results/gpu/profile.json``);
* ``KVCM_BLOCK_TOKENS``: tokens per offloaded block (default 16);
* ``KVCM_STATS``: if set, a JSON file the policy rewrites with its counters
  (read by the replay driver and the live dashboard).
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import asdict

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus, order_request_keys

from src.hardware import load_profile
from src.vllm_ext import gpu_policy
from src.vllm_ext.gpu_policy import MtdsChooser
from src.vllm_ext.scoring import BlockTable

gpu_policy.install()  # stage 3, if KVCM_GPU_POLICY is set

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class _Chain:
    """Per-request scratch state: the chain id this policy gave the request."""

    def __init__(self, owner: object, chain: int):
        self.owner = owner
        self.chain = chain


class _StatsWriter:
    def __init__(self, name: str):
        self.path = os.environ.get("KVCM_STATS")
        self.name = name
        self._last = 0.0

    def maybe_write(self, payload: dict, force: bool = False) -> None:
        if not self.path:
            return
        now = time.monotonic()
        if not force and now - self._last < 1.0:
            return
        self._last = now
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"policy": self.name, "time": time.time(), **payload}, fh)
        os.replace(tmp, self.path)


class CostAwarePolicy(CachePolicy):
    """CPU-tier eviction by expected delay (ms), prefix-aware. See ``scoring.py``."""

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        profile = load_profile(os.environ.get("KVCM_PROFILE", os.path.join(_REPO, "results", "gpu", "profile.json")))
        self.table = BlockTable(profile, block_tokens=int(os.environ.get("KVCM_BLOCK_TOKENS", "16")),
                                cpu_utilization=lambda: len(self.chunks) / max(1, self.cache_capacity))
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._evictable: set[OffloadKey] = set()
        self._stats = _StatsWriter(type(self).__name__)
        self.evictions = 0

    def _chain(self, req_context: ReqContext) -> int:
        state = req_context.get_state(_Chain)
        if state is None or state.owner is not self:
            state = _Chain(self, self.table.new_chain())
            req_context.set_state(state)
        return state.chain

    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    def insert(self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext) -> None:
        self.chunks[key] = chunk
        self.table.add(key, self._chain(req_context), req_context.get_offload_key_position(key))
        if chunk.ref_cnt == 0:
            self._evictable.add(key)

    def remove(self, key: OffloadKey) -> None:
        self.chunks.pop(key, None)
        self._evictable.discard(key)
        self.table.remove(key)

    def on_request_access(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        self.table.touch(keys, self._chain(req_context), req_context.get_offload_key_position, count=False)

    def on_request_finished(self, key_groups: Sequence[Sequence[OffloadKey]], insertion_only_keys: set[OffloadKey],
                            reused_keys: set[OffloadKey], req_context: ReqContext) -> None:
        keys = order_request_keys(key_groups, req_context)
        chain = self._chain(req_context)
        positions = req_context.get_offload_key_position
        self.table.touch([k for k in keys if k in reused_keys], chain, positions, count=True)
        self.table.touch([k for k in keys if k not in reused_keys], chain, positions, count=False)
        self._stats.maybe_write(self.snapshot())

    def evict(self, n: int, protected: set[OffloadKey]) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        chosen = self.table.victims(n, self._evictable, protected)
        if chosen is None:
            return None
        out = []
        for key in chosen:
            chunk = self.chunks.pop(key)
            assert chunk.ref_cnt == 0
            self._evictable.discard(key)
            self.table.remove(key)
            out.append((key, chunk))
        self.evictions += len(out)
        return out

    def clear(self) -> None:
        self.chunks.clear()
        self._evictable.clear()
        self.table.clear()

    def mark_evictable(self, key: OffloadKey) -> None:
        if key in self.chunks:
            self._evictable.add(key)

    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.discard(key)

    def snapshot(self) -> dict:
        return {"resident": len(self.chunks), "capacity": self.cache_capacity, "evictions": self.evictions,
                **asdict(self.table.stats)}


class FIFOPolicy(CachePolicy):
    """First in, first out: the oldest stored block goes first, whatever its use."""

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: OrderedDict[OffloadKey, ChunkStatus] = OrderedDict()
        self._evictable: set[OffloadKey] = set()

    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    def insert(self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext) -> None:
        self.chunks[key] = chunk
        if chunk.ref_cnt == 0:
            self._evictable.add(key)

    def remove(self, key: OffloadKey) -> None:
        self.chunks.pop(key, None)
        self._evictable.discard(key)

    def on_request_finished(self, key_groups, insertion_only_keys, reused_keys, req_context) -> None:
        return

    def evict(self, n: int, protected: set[OffloadKey]) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []
        chosen = [k for k in self.chunks if k in self._evictable and k not in protected][:n]
        if len(chosen) < n:
            return None
        out = []
        for key in chosen:
            out.append((key, self.chunks.pop(key)))
            self._evictable.discard(key)
        return out

    def clear(self) -> None:
        self.chunks.clear()
        self._evictable.clear()

    def mark_evictable(self, key: OffloadKey) -> None:
        if key in self.chunks:
            self._evictable.add(key)

    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.discard(key)


class _Choosable:
    """``in``: evictable and not protected."""

    def __init__(self, evictable: set, protected: set):
        self.evictable, self.protected = evictable, protected

    def __contains__(self, key: object) -> bool:
        return key in self.evictable and key not in self.protected


class MTDSPolicy(CachePolicy):
    """
    The base paper's static thresholds on the CPU tier (``gpu_policy.MtdsChooser``): when
    the tier is fuller than level L1 (L2), blocks read by fewer than U1 (U2) of the requests
    seen go first, oldest first; then least recently used.
    """

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._evictable: set[OffloadKey] = set()
        self.chooser = MtdsChooser()
        self.evictions = 0
        self._stats = _StatsWriter(type(self).__name__)

    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    def insert(self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext) -> None:
        self.chunks[key] = chunk
        self.chooser.cached(key, key, None)
        if chunk.ref_cnt == 0:
            self._evictable.add(key)

    def remove(self, key: OffloadKey) -> None:
        self.chunks.pop(key, None)
        self._evictable.discard(key)
        self.chooser.uncached(key)

    def on_request_finished(self, key_groups: Sequence[Sequence[OffloadKey]], insertion_only_keys: set[OffloadKey],
                            reused_keys: set[OffloadKey], req_context: ReqContext) -> None:
        keys = order_request_keys(key_groups, req_context)
        self.chooser.hit([k for k in keys if k in reused_keys and k in self.chunks])
        self.chooser.released([k for k in keys if k in self.chunks])
        self._stats.maybe_write({"resident": len(self.chunks), "capacity": self.cache_capacity,
                                 "evictions": self.evictions, "requests": self.chooser.requests})

    def evict(self, n: int, protected: set[OffloadKey]) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []
        occupancy = len(self.chunks) / max(1, self.cache_capacity)
        chosen = self.chooser.choose(n, _Choosable(self._evictable, protected), occupancy)
        if chosen is None:
            return None
        out = []
        for key in chosen:
            chunk = self.chunks.pop(key)
            self._evictable.discard(key)
            self.chooser.uncached(key)
            out.append((key, chunk))
        self.evictions += len(out)
        return out

    def clear(self) -> None:
        self.chunks.clear()
        self._evictable.clear()
        self.chooser.clear()

    def mark_evictable(self, key: OffloadKey) -> None:
        if key in self.chunks:
            self._evictable.add(key)

    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.discard(key)
