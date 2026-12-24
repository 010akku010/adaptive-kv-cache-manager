"""
gpu_policy.py -- stage 3: the decision engine on vLLM's GPU tier.

vLLM keeps finished requests' KV blocks on the GPU as a prefix cache and, when
it needs room, reuses the least recently freed one (LRU). This module lets a
policy choose those victims instead:

* ``cost-aware`` (ours): the millisecond cost model prices what losing each
  block's GPU copy would cost -- expected reads x the cheapest way back. A
  block whose host copy exists (stage 2 stored it, full or int8) costs a PCIe
  load; one without costs a recompute. Prefix-aware as on the host tier: the
  tail of a chain goes before its head, and blocks behind a dropped one are
  dead (vLLM cannot reach them) and go first.
* ``fifo``: the block cached earliest goes first, whatever its use.
* ``mtds``: the base paper's static thresholds (as ``policies.MTDSStylePolicy``):
  above capacity level L1 (L2), blocks whose utilization -- reads / requests
  seen -- is below U1 (U2) go first, oldest first; then least recently used.

Together with stage 2 this covers the proposal's actions for every block that
leaves the GPU: KEEP (not chosen), MIGRATE (a full-precision host copy),
COMPRESS_MIGRATE (an int8 host copy), EVICT (no host copy). Compressing a block
in place on the GPU is not possible: vLLM's attention kernels read one KV dtype.

How it is attached: vLLM has no per-block GPU hook, so ``install()`` wraps six
methods of vLLM's ``BlockPool`` (allocate, free, touch, hash insert, hash
removal and prefix-cache reset). It changes only the order in which free cached blocks are reused --
never which blocks are free, never the KV data -- so vLLM's correctness does
not depend on it. ``install()`` runs from vLLM's ``vllm.general_plugins``
entry point (``pyproject.toml``) and also when ``spec.py`` or ``policy.py`` is
imported in vLLM's engine core; it does nothing unless ``KVCM_GPU_POLICY`` is
set. ``KVCM_GPU_STATS``: a JSON file the tracker rewrites about once a second.

The bookkeeping (``GpuTracker`` and the choosers) has no vLLM import and is
unit-tested on CPU (tests/test_vllm_gpu_policy.py).
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Callable, Container, Dict, Iterable, List, Optional, Sequence

from src.clock import Clock
from src.costmodel import MsParams
from src.hardware import ServingProfile
from src.vllm_ext.scoring import BlockTable

POLICIES = ("cost-aware", "fifo", "mtds")

# Host tier lookup, registered by spec.py's manager (same process): hash -> "full", "int8" or None.
HostLookup = Callable[[bytes], Optional[str]]
_host_lookup: Optional[HostLookup] = None


def register_host_lookup(fn: Optional[HostLookup]) -> None:
    global _host_lookup
    _host_lookup = fn


def host_copy(block_hash: bytes) -> Optional[str]:
    return _host_lookup(block_hash) if _host_lookup is not None else None


@dataclass
class GpuStats:
    allocations: int = 0  # get_new_blocks calls
    reordered: int = 0  # calls where the policy chose the victims
    victims: int = 0
    victims_with_host_copy: int = 0
    dead_victims: int = 0
    fallbacks: int = 0  # the policy could not choose enough; vLLM's order was kept
    hits: int = 0  # cached blocks reused from the GPU
    cached: int = 0
    choose_s: float = 0.0  # time spent choosing victims (scheduler overhead)
    hook_s: float = 0.0  # time spent in the other hooks
    usage_samples: int = 0
    usage_sum: float = 0.0  # share of GPU blocks held by running requests, sampled per allocation
    resident: int = 0  # cached blocks on the GPU now (in use or free)
    resident_sum: int = 0  # summed per allocation, for the mean


# ---------------------------------------------------------------------------
# Choosers: given the free cached blocks, which m go first
# ---------------------------------------------------------------------------

class _Chooser:
    def cached(self, block_id: int, block_hash: bytes, position: Optional[int]) -> None: ...
    def uncached(self, block_id: int) -> None: ...
    def hit(self, block_ids: Sequence[int]) -> None: ...
    def released(self, block_ids: Sequence[int]) -> None: ...
    def clear(self) -> None: ...

    def choose(self, m: int, free: Container[int], occupancy: float) -> Optional[List[int]]:
        raise NotImplementedError


class CostAwareChooser(_Chooser):
    """Cheapest expected delay first; the delay is reads x (host load if a host copy exists, else recompute)."""

    def __init__(self, profile: ServingProfile, block_tokens: int = 16, params: Optional[MsParams] = None,
                 lookup: Callable[[bytes], Optional[str]] = host_copy, rescore_interval_s: float = 1.0,
                 clock: Optional[Clock] = None) -> None:
        self.table = _GpuTable(profile, block_tokens=block_tokens, params=params or MsParams(),
                               rescore_interval_s=rescore_interval_s)
        if clock is not None:  # tests: rebuild the engine on a manual clock
            self.table.clock = clock
            self.table.__post_init__()
        self.table.reload_ms = self._reload_ms
        self.hashes: Dict[int, bytes] = {}
        self.lookup = lookup
        cm = self.table.cost_model
        mb = cm.block_mb
        self._ms = {
            None: cm.recompute_ms_per_mb * mb,
            "full": profile.transfer_ms(mb),
            "int8": profile.transfer_ms(mb / 2) + profile.decompress_ms_per_mb * mb / 2
            + self.table.params.quality_penalty_ms,
        }

    def _reload_ms(self, block_id: int) -> float:
        h = self.hashes.get(block_id)
        return self._ms.get(self.lookup(h) if h is not None else None, self._ms[None])

    def cached(self, block_id: int, block_hash: bytes, position: Optional[int]) -> None:
        self.hashes[block_id] = block_hash
        self.table.add(block_id, self.table.new_chain(), position)

    def uncached(self, block_id: int) -> None:
        self.hashes.pop(block_id, None)
        self.table.remove(block_id)

    def hit(self, block_ids: Sequence[int]) -> None:
        for b in block_ids:
            e = self.table.entries.get(b)
            if e is not None:
                self.table.touch([b], e.chain, lambda _k: None, count=True)

    def released(self, block_ids: Sequence[int]) -> None:
        ids = [b for b in block_ids if b in self.table.entries]
        if ids:
            self.table.touch(ids, self.table.new_chain(), lambda _k: None, count=False)

    def clear(self) -> None:
        self.hashes.clear()
        self.table.clear()

    def choose(self, m: int, free: Container[int], occupancy: float) -> Optional[List[int]]:
        chosen = self.table.victims(m, free, set())  # type: ignore[arg-type]
        return None if chosen is None else [int(b) for b in chosen]  # type: ignore[call-overload]

    def has_host_copy(self, block_id: int) -> bool:
        h = self.hashes.get(block_id)
        return h is not None and self.lookup(h) is not None

    def is_dead(self, block_id: int) -> bool:
        e = self.table.entries.get(block_id)
        return e is not None and e.dead


class _GpuTable(BlockTable):
    """
    ``BlockTable`` whose eviction cost is reads x the cheapest way back to the GPU.

    Dropping a block from the GPU also makes the blocks after it in its chain unreachable
    (vLLM matches a prefix and stops at the first miss), so a block is priced at its own
    expected delay plus that of every later block in its chain. The price then never rises
    from a chain's head to its tail, and the tail goes first, as it must: with per-block
    prices alone, a head whose host copy makes it cheap to reload went before its own tail
    and took the whole chain with it.
    """

    reload_ms: Callable[[int], float]

    def eviction_cost_ms(self, key) -> float:  # type: ignore[override]
        entry = self.entries[key]
        if entry.dead:
            return 0.0
        return self.engine.expected_reads(entry.block) * self.reload_ms(key)

    def _rescore(self) -> None:
        now = self.clock.now()
        if now - self._order_time < self.rescore_interval_s and self._order:
            return
        cost = {k: self.eviction_cost_ms(k) for k in self.entries}
        for chain in self._chains.values():
            if len(chain) < 2:
                continue
            total = 0.0
            for pos in sorted((p for p in chain if p >= 0), reverse=True):  # tail to head
                k = chain[pos]
                if k in cost and not self.entries[k].dead:
                    total += cost[k]
                    cost[k] = total
        scored = sorted(((cost[k], -e.position, k) for k, e in self.entries.items()), key=lambda t: (t[0], t[1]))
        self._order = [k for _, _, k in scored]
        self._order_time = now
        self._cursor = 0
        self.stats.rescoring_passes += 1
        self.stats.scored_blocks += len(scored)


class FifoChooser(_Chooser):
    """The block cached earliest goes first."""

    def __init__(self) -> None:
        self.order: OrderedDict[int, None] = OrderedDict()

    def cached(self, block_id: int, block_hash: bytes, position: Optional[int]) -> None:
        self.order[block_id] = None

    def uncached(self, block_id: int) -> None:
        self.order.pop(block_id, None)

    def clear(self) -> None:
        self.order.clear()

    def choose(self, m: int, free: Container[int], occupancy: float) -> Optional[List[int]]:
        out: List[int] = []
        for b in self.order:
            if len(out) == m:
                break
            if b in free:
                out.append(b)
        return out if len(out) == m else None


class MtdsChooser(_Chooser):
    """
    Static thresholds, as ``policies.MTDSStylePolicy``: at occupancy >= ``level1`` (``level2``)
    blocks with utilization (reads / requests seen) below ``u1`` (``u2``) go first, oldest
    first; anything still needed comes least recently used first.
    """

    def __init__(self, level1: float = 0.75, level2: float = 0.90, u1: float = 0.01, u2: float = 0.10) -> None:
        if not (0.0 < level1 < level2 <= 1.0 and 0.0 < u1 < u2):
            raise ValueError("require 0 < level1 < level2 <= 1 and 0 < u1 < u2")
        self.level1, self.level2, self.u1, self.u2 = level1, level2, u1, u2
        self.created: OrderedDict[int, None] = OrderedDict()
        self.recent: OrderedDict[int, None] = OrderedDict()  # least recently used first
        self.reads: Dict[int, int] = {}
        self.requests = 0

    def cached(self, block_id: int, block_hash: bytes, position: Optional[int]) -> None:
        self.created[block_id] = None
        self.recent[block_id] = None
        self.reads[block_id] = 0

    def uncached(self, block_id: int) -> None:
        self.created.pop(block_id, None)
        self.recent.pop(block_id, None)
        self.reads.pop(block_id, None)

    def hit(self, block_ids: Sequence[int]) -> None:
        for b in block_ids:
            if b in self.reads:
                self.reads[b] += 1
                self.recent.move_to_end(b)

    def released(self, block_ids: Sequence[int]) -> None:
        self.requests += 1
        for b in block_ids:
            if b in self.recent:
                self.recent.move_to_end(b)

    def clear(self) -> None:
        self.created.clear()
        self.recent.clear()
        self.reads.clear()
        self.requests = 0

    def threshold(self, occupancy: float) -> float:
        if occupancy >= self.level2:
            return self.u2
        if occupancy >= self.level1:
            return self.u1
        return 0.0

    def choose(self, m: int, free: Container[int], occupancy: float) -> Optional[List[int]]:
        out: List[int] = []
        taken = set()
        u = self.threshold(occupancy)
        n = max(1, self.requests)
        if u > 0.0:
            for b in self.created:
                if len(out) == m:
                    break
                if b in free and self.reads[b] / n < u:
                    out.append(b)
                    taken.add(b)
        for b in self.recent:
            if len(out) == m:
                break
            if b in free and b not in taken:
                out.append(b)
        return out if len(out) == m else None


# ---------------------------------------------------------------------------
# The tracker: vLLM's events in, victims out
# ---------------------------------------------------------------------------

class GpuTracker:
    """One per vLLM GPU ``BlockPool``. All block ids are vLLM's GPU block ids."""

    def __init__(self, chooser: _Chooser, name: str, stats_path: Optional[str] = None) -> None:
        self.chooser = chooser
        self.name = name
        self.stats = GpuStats()
        self.stats_path = stats_path
        self._last_write = 0.0

    def cached(self, block_id: int, block_hash: bytes, position: Optional[int]) -> None:
        t = time.perf_counter()
        self.stats.cached += 1
        self.stats.resident += 1
        self.chooser.cached(block_id, block_hash, position)
        self.stats.hook_s += time.perf_counter() - t

    def uncached(self, block_id: int) -> None:
        t = time.perf_counter()
        self.stats.resident -= 1
        self.chooser.uncached(block_id)
        self.stats.hook_s += time.perf_counter() - t

    def hit(self, block_ids: Sequence[int]) -> None:
        if not block_ids:
            return
        t = time.perf_counter()
        self.stats.hits += len(block_ids)
        self.chooser.hit(block_ids)
        self.stats.hook_s += time.perf_counter() - t

    def released(self, block_ids: Sequence[int]) -> None:
        t = time.perf_counter()
        self.chooser.released(block_ids)
        self.stats.hook_s += time.perf_counter() - t

    def clear(self) -> None:
        self.chooser.clear()
        self.stats.resident = 0

    def sample(self, usage: float) -> None:
        self.stats.usage_samples += 1
        self.stats.usage_sum += usage
        self.stats.resident_sum += self.stats.resident

    def choose(self, m: int, free: Container[int], occupancy: float) -> Optional[List[int]]:
        """``m`` free cached blocks to reuse now, or None to keep vLLM's own order."""
        t = time.perf_counter()
        self.stats.allocations += 1
        chosen = self.chooser.choose(m, free, occupancy) if m > 0 else []
        if m > 0:
            if chosen is None:
                self.stats.fallbacks += 1
            else:
                self.stats.reordered += 1
                self.stats.victims += len(chosen)
                if isinstance(self.chooser, CostAwareChooser):
                    self.stats.victims_with_host_copy += sum(self.chooser.has_host_copy(b) for b in chosen)
                    self.stats.dead_victims += sum(self.chooser.is_dead(b) for b in chosen)
        self.stats.choose_s += time.perf_counter() - t
        self.maybe_write()
        return chosen

    def snapshot(self) -> dict:
        s = asdict(self.stats)
        n = max(1, self.stats.usage_samples)
        s["mean_usage"] = self.stats.usage_sum / n
        s["mean_resident_blocks"] = self.stats.resident_sum / n
        return {"gpu_policy": self.name, "time": time.time(), **s}

    def maybe_write(self, force: bool = False) -> None:
        if not self.stats_path:
            return
        now = time.monotonic()
        if not force and now - self._last_write < 1.0:
            return
        self._last_write = now
        tmp = f"{self.stats_path}.{os.getpid()}.tmp"  # one per process: several may share the path
        try:
            with open(tmp, "w") as fh:
                json.dump(self.snapshot(), fh)
            os.replace(tmp, self.stats_path)
        except OSError:  # the counters are optional: never let them fail vLLM's allocation
            pass


def make_chooser(name: str, profile: Optional[ServingProfile] = None, block_tokens: int = 16) -> _Chooser:
    if name == "cost-aware":
        if profile is None:
            raise ValueError("cost-aware needs a serving profile")
        return CostAwareChooser(profile, block_tokens=block_tokens)
    if name == "fifo":
        return FifoChooser()
    if name == "mtds":
        return MtdsChooser()
    raise ValueError(f"unknown GPU policy {name!r}; one of {POLICIES}")


# ---------------------------------------------------------------------------
# Attaching to vLLM
# ---------------------------------------------------------------------------

_installed: Optional[str] = None  # the policy installed in this process
_originals: Dict[str, Callable] = {}


def install(name: Optional[str] = None) -> bool:
    """
    Wrap vLLM's ``BlockPool`` so the named policy (default: ``KVCM_GPU_POLICY``) picks GPU victims.
    Idempotent; returns whether a policy is active. Needs vLLM 0.34. Asking for a different policy
    than the one already installed raises ``ValueError`` (call ``uninstall()`` first).
    """
    global _installed
    name = name or os.environ.get("KVCM_GPU_POLICY") or None
    if name is None or name == "lru":
        return False
    if name not in POLICIES:
        raise ValueError(f"KVCM_GPU_POLICY={name!r}; one of {POLICIES} or lru")
    if _installed:
        if _installed != name:
            raise ValueError(f"GPU policy {_installed!r} is already installed; cannot switch to {name!r}")
        return True

    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

    from src.hardware import load_profile

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    profile_path = os.environ.get("KVCM_PROFILE", os.path.join(repo, "results", "gpu", "profile.json"))
    stats_path = os.environ.get("KVCM_GPU_STATS")

    orig_get_new = BlockPool.get_new_blocks
    orig_free = BlockPool.free_blocks
    orig_touch = BlockPool.touch
    orig_insert = BlockPool._insert_block_hash
    orig_remove = BlockPool._remove_cached_block_hashes
    orig_reset = BlockPool.reset_prefix_cache
    _originals.update(get_new_blocks=orig_get_new, free_blocks=orig_free, touch=orig_touch,
                      _insert_block_hash=orig_insert, _remove_cached_block_hashes=orig_remove,
                      reset_prefix_cache=orig_reset)

    def tracker_of(pool: BlockPool) -> Optional[GpuTracker]:
        tr = pool.__dict__.get("_kvcm_tracker", False)
        if tr is False:
            tr = None
            if getattr(pool, "medium", "GPU") == "GPU" and pool.enable_caching:
                profile = load_profile(profile_path) if name == "cost-aware" else None  # FIFO / MTDS need none
                chooser = make_chooser(name, profile, pool.hash_block_size)
                tr = GpuTracker(chooser, name, stats_path)
            pool.__dict__["_kvcm_tracker"] = tr
        return tr

    class _Free:
        """``in``: the block is free (in vLLM's free queue) and still cached."""

        def __init__(self, blocks: List[KVCacheBlock]):
            self.blocks = blocks

        def __contains__(self, block_id: object) -> bool:
            if not isinstance(block_id, int):
                return False
            b = self.blocks[block_id]
            return b.ref_cnt == 0 and b.block_hash is not None and not b.is_null

    def get_new_blocks(self: BlockPool, num_blocks: int) -> List[KVCacheBlock]:
        tr = tracker_of(self)
        if tr is not None and 0 < num_blocks <= self.get_num_free_blocks():
            q = self.free_block_queue
            # Blocks without a hash sit at the front (vLLM prepends them): reuse those first.
            uncached, b = 0, q.fake_free_list_head.next_free_block
            while uncached < num_blocks and b is not None and b is not q.fake_free_list_tail and b.block_hash is None:
                uncached += 1
                b = b.next_free_block
            m = num_blocks - uncached
            total = self.num_gpu_blocks
            tr.sample(usage=1.0 - q.num_free_blocks / total)
            if m > 0:
                # The run of hash-less blocks stopped short of num_blocks, so it is all of them:
                # every other block holds KV (running or cached), and the pool is that full.
                chosen = tr.choose(m, _Free(self.blocks), occupancy=1.0 - uncached / total)
                if chosen:
                    victims = [self.blocks[i] for i in chosen]
                    for v in victims:
                        q.remove(v)
                    q.prepend_n(victims)
        return orig_get_new(self, num_blocks)

    def free_blocks(self: BlockPool, ordered_blocks: Iterable[KVCacheBlock], evict_first: bool = False) -> None:
        blocks = list(ordered_blocks)
        tr = tracker_of(self)
        if tr is not None:
            tr.released([b.block_id for b in blocks if b.block_hash is not None and not b.is_null
                         and (b.pool is None or b.pool() is self)])
        return orig_free(self, blocks, evict_first=evict_first)

    def touch(self: BlockPool, blocks: Sequence[KVCacheBlock]) -> None:
        tr = tracker_of(self)
        if tr is not None:
            tr.hit([b.block_id for b in blocks if not b.is_null and b.block_hash is not None])
        return orig_touch(self, blocks)

    def _insert_block_hash(self: BlockPool, block_hash_with_group_id, block: KVCacheBlock, num_tokens) -> None:
        new = block.block_hash is None
        orig_insert(self, block_hash_with_group_id, block, num_tokens)
        if new and block.block_hash is not None:
            tr = tracker_of(self)
            if tr is not None:
                tr.cached(block.block_id, bytes(block.block_hash), block.block_hash_num_tokens)

    def _remove_cached_block_hashes(self: BlockPool, block: KVCacheBlock):
        if block.block_hash is not None:
            tr = tracker_of(self)
            if tr is not None:
                tr.uncached(block.block_id)
        return orig_remove(self, block)

    def reset_prefix_cache(self: BlockPool) -> bool:
        ok = orig_reset(self)
        tr = tracker_of(self)
        if ok and tr is not None:
            tr.clear()
        return ok

    BlockPool.get_new_blocks = get_new_blocks  # type: ignore[method-assign]
    BlockPool.free_blocks = free_blocks  # type: ignore[method-assign]
    BlockPool.touch = touch  # type: ignore[method-assign]
    BlockPool._insert_block_hash = _insert_block_hash  # type: ignore[method-assign]
    BlockPool._remove_cached_block_hashes = _remove_cached_block_hashes  # type: ignore[method-assign]
    BlockPool.reset_prefix_cache = reset_prefix_cache  # type: ignore[method-assign]
    _installed = name
    return True


def uninstall() -> None:
    """Restore vLLM's own ``BlockPool`` methods (pools created earlier keep their trackers but no hooks)."""
    global _installed
    if not _installed:
        return
    from vllm.v1.core.block_pool import BlockPool

    for attr, fn in _originals.items():
        setattr(BlockPool, attr, fn)
    _originals.clear()
    _installed = None


def register() -> None:
    """``vllm.general_plugins`` entry point: runs in every vLLM process; acts only if KVCM_GPU_POLICY is set."""
    install()
