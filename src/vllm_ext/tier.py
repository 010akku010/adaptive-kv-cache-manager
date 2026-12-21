"""
tier.py -- stage 2: the decision engine chooses how each block is kept on vLLM's CPU tier.

No vLLM or torch import: everything here is bookkeeping and pricing, tested
without a GPU (``tests/test_vllm_tier.py``). ``spec.py`` adapts it to vLLM's
``OffloadingManager`` and supplies the worker that moves the bytes.

What the engine decides
-----------------------
vLLM offers every newly computed block to the offload tier while keeping its
GPU copy in the prefix cache (which vLLM itself evicts, LRU). For each offered
block the unchanged millisecond engine (``MsImportanceEngine``) prices the
three ways the CPU tier can hold it:

* **full** -- store at full precision (the engine's MIGRATE): two host slots;
  a later read costs one transfer;
* **int8** -- store quantized (COMPRESS_MIGRATE): one host slot; a later read
  costs half the transfer, a dequantization and the quality penalty;
* **skip** -- do not store (EVICT): no host memory; a later read, once the GPU
  copy is gone, costs a recomputation.

All three free the same GPU memory, so the engine's choice (highest Net
Utility = benefit - cost) is the cheapest expected delay, including the host
memory's shadow price at the tier's current utilization. With the price free
below half utilization (``cpu_price_knee``), an empty tier stores everything
at full precision, a filling tier switches to int8, and only a full, valuable
tier stops storing. KEEP and COMPRESS (on the GPU) are not choices here: vLLM
keeps the GPU copy anyway.

When the tier is full, victims are chosen by ``BlockTable`` (stage 1): dead
prefix tails first, then the cheapest expected delay per slot freed.

Slots
-----
The tier is a pool of equal *slots*. A slot holds one layer-page of an int8
block (int8 values plus one fp16 scale per ``head_dim`` values); a
full-precision page spans two slots, which need not be adjacent. So int8
doubles what the tier holds, and no compaction is ever needed.
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Set, Tuple

from src.clock import Clock
from src.costmodel import MsParams
from src.hardware import ServingProfile
from src.metadata_collector import KVBlock, Tier
from src.vllm_ext.scoring import BlockTable, _WallClock

Key = Hashable

FULL, INT8, SKIP = "full", "int8", "skip"
MODES = ("adaptive", FULL, INT8)
# The engine's names for the three choices.
_ACTION_OF = {"MIGRATE": FULL, "COMPRESS_MIGRATE": INT8, "EVICT": SKIP}
SLOT_ALIGN = 16


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _timed(fn: Callable) -> Callable:
    """Adds the call's duration to ``self.stats.manager_s`` (the scheduler-side overhead)."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(self, *args, **kwargs)
        finally:
            self.stats.manager_s += time.perf_counter() - t0
    return wrapper


@dataclass(frozen=True)
class PageFormat:
    """One layer's page of one block, and the slot size that holds its int8 form."""

    page_bytes: int
    head_dim: int
    dtype_bytes: int = 2

    def __post_init__(self) -> None:
        if self.page_bytes <= 0 or self.page_bytes % self.dtype_bytes:
            raise ValueError("page_bytes must be a positive multiple of dtype_bytes")
        if self.values % self.head_dim:
            raise ValueError(f"a page of {self.values} values is not a whole number of head_dim={self.head_dim} vectors")
        if self.full_slots != 2:
            raise ValueError("int8 must halve the page for the two-slot layout")

    @property
    def values(self) -> int:
        return self.page_bytes // self.dtype_bytes

    @property
    def groups(self) -> int:
        """Quantization groups per page: one fp16 scale per head_dim vector."""
        return self.values // self.head_dim

    @property
    def int8_bytes(self) -> int:
        return self.values + 2 * self.groups

    @property
    def slot_bytes(self) -> int:
        return _round_up(max(self.int8_bytes, -(-self.page_bytes // 2)), SLOT_ALIGN)

    @property
    def full_slots(self) -> int:
        return -(-self.page_bytes // self.slot_bytes)

    def slots_for(self, kind: str) -> int:
        return {FULL: self.full_slots, INT8: 1, SKIP: 0}[kind]


@dataclass
class _Slotted:
    slots: Tuple[int, ...]
    kind: str  # FULL or INT8
    ready: bool = False  # the store finished; readable
    ref_cnt: int = 0  # loads in flight


@dataclass
class Plan:
    """Where a load or store goes: for each key (in order) its slots (-1 = unused) and form."""

    keys: List[Key]
    slots: List[Tuple[int, int]]
    int8: List[bool]


@dataclass
class StoreResult:
    plan: Plan
    evicted: List[Key]


@dataclass
class TierStats:
    offered: int = 0
    stored_full: int = 0
    stored_int8: int = 0
    skipped: int = 0
    evicted: int = 0
    loaded_full: int = 0
    loaded_int8: int = 0
    store_failures: int = 0
    allocation_failures: int = 0
    manager_s: float = 0.0  # time spent in this class (scheduler-side overhead)


@dataclass
class OffloadTier:
    num_slots: int
    fmt: PageFormat
    profile: ServingProfile
    mode: str = "adaptive"
    params: MsParams = field(default_factory=MsParams)
    block_tokens: int = 16
    clock: Clock = field(default_factory=_WallClock)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.num_slots < self.fmt.full_slots:
            raise ValueError("the tier must hold at least one full-precision block")
        self.table = BlockTable(self.profile, block_tokens=self.block_tokens, params=self.params, clock=self.clock,
                                cpu_utilization=self.utilization, size_of=self._size_of)
        self.entries: Dict[Key, _Slotted] = {}
        self._free: List[int] = list(range(self.num_slots - 1, -1, -1))
        self._evictable: Set[Key] = set()
        self.stats = TierStats()

    # ------------------------------------------------------------------ state
    def utilization(self) -> float:
        return 1.0 - len(self._free) / self.num_slots

    def _size_of(self, key: Key) -> int:
        return len(self.entries[key].slots)

    def lookup(self, key: Key) -> str:
        """'miss', 'pending' (store in flight) or 'hit'."""
        e = self.entries.get(key)
        return "miss" if e is None else ("hit" if e.ready else "pending")

    def held_as(self, key: Key) -> Optional[str]:
        """How a readable block is held: FULL or INT8; None if absent or still being stored."""
        e = self.entries.get(key)
        return e.kind if e is not None and e.ready else None

    # ------------------------------------------------------------------ pricing
    def decide(self) -> str:
        """How to hold a block offered now: FULL, INT8 or SKIP (``mode`` fixes it for ablations)."""
        if self.mode != "adaptive":
            return self.mode
        mb = self.table.cost_model.block_mb
        now = self.clock.now()
        block = KVBlock(
            block_id="offer", size_mb=mb, created_at=now, last_access=now, access_count=1, location=Tier.GPU,
            migration_cost_ms=self.profile.transfer_ms(mb),
            compression_benefit_mb=mb * (1.0 - 1.0 / self.fmt.full_slots),
        )
        values = self.table.engine.compute_action_values(block, gpu_pressure=1.0)
        best, best_net = SKIP, float("-inf")
        for action, kind in _ACTION_OF.items():
            est = values.get(action)
            if est is not None and est.benefit - est.cost > best_net:
                best, best_net = kind, est.benefit - est.cost
        return best

    # ------------------------------------------------------------------ stores
    @_timed
    def prepare_store(self, keys: Sequence[Key], chain: int,
                      position: Callable[[Key], Optional[int]]) -> Optional[StoreResult]:
        """
        Offer ``keys`` (in vLLM's order). Returns the keys to store with their slots, in that
        order, and the keys evicted to make room; None if the tier cannot make room (vLLM then
        counts an allocation failure and keeps the blocks on the GPU only).
        """
        keys = list(keys)
        offered = [k for k in keys if k not in self.entries]
        existing = [k for k in keys if k in self.entries and self.entries[k].ready]
        if existing:
            self.table.touch(existing, chain, position, count=False)
        # Blocks offered together have the same age and see the same tier: one price for all.
        kind = self.decide() if offered else SKIP
        to_store = [] if kind == SKIP else offered
        need = self.fmt.slots_for(kind) * len(to_store)
        evicted: List[Key] = []
        if need > len(self._free):
            victims = self.table.victims_for_slots(need - len(self._free), self._evictable, set(keys))
            if victims is None:
                self.stats.allocation_failures += 1
                return None
            for key in victims:
                self._drop(key)
            evicted = victims
            self.stats.evicted += len(victims)
        self.stats.offered += len(offered)
        self.stats.skipped += len(offered) - len(to_store)
        slots: List[Tuple[int, int]] = []
        int8: List[bool] = []
        for key in to_store:
            got = tuple(self._free.pop() for _ in range(self.fmt.slots_for(kind)))
            self.entries[key] = _Slotted(slots=got, kind=kind)
            self.table.add(key, chain, position(key))
            slots.append((got[0], got[1] if len(got) > 1 else -1))
            int8.append(kind == INT8)
            if kind == INT8:
                self.stats.stored_int8 += 1
            else:
                self.stats.stored_full += 1
        return StoreResult(Plan(to_store, slots, int8), evicted)

    @_timed
    def complete_store(self, keys: Sequence[Key], success: bool = True) -> List[Key]:
        """Stores finished. On failure the blocks are dropped; returns the keys removed."""
        removed: List[Key] = []
        for key in keys:
            e = self.entries.get(key)
            if e is None or e.ready:
                continue
            if success:
                e.ready = True
                self._evictable.add(key)
            else:
                self._drop(key)
                removed.append(key)
                self.stats.store_failures += 1
        return removed

    # ------------------------------------------------------------------ loads
    @_timed
    def prepare_load(self, keys: Sequence[Key], chain: int, position: Callable[[Key], Optional[int]]) -> Plan:
        """Pin ``keys`` (all must be hits) and say where each is."""
        slots: List[Tuple[int, int]] = []
        int8: List[bool] = []
        for key in keys:
            e = self.entries.get(key)
            if e is None or not e.ready:
                raise KeyError(f"block {key!r} is not readable on the CPU tier")
            e.ref_cnt += 1
            self._evictable.discard(key)
            slots.append((e.slots[0], e.slots[1] if len(e.slots) > 1 else -1))
            int8.append(e.kind == INT8)
            if e.kind == INT8:
                self.stats.loaded_int8 += 1
            else:
                self.stats.loaded_full += 1
        self.table.touch(keys, chain, position, count=True)
        return Plan(list(keys), slots, int8)

    @_timed
    def complete_load(self, keys: Sequence[Key]) -> None:
        for key in keys:
            e = self.entries.get(key)
            if e is None:
                continue
            if e.ref_cnt <= 0:
                raise RuntimeError(f"complete_load of {key!r} without a matching prepare_load")
            e.ref_cnt -= 1
            if e.ref_cnt == 0:
                self._evictable.add(key)

    # ------------------------------------------------------------------ misc
    def touch(self, keys: Sequence[Key], chain: int, position: Callable[[Key], Optional[int]]) -> None:
        """A request ended: refresh the chain and positions of the blocks it used."""
        self.table.touch([k for k in keys if k in self.entries], chain, position, count=False)

    def new_chain(self) -> int:
        return self.table.new_chain()

    def _drop(self, key: Key) -> None:
        e = self.entries.pop(key)
        if e.ref_cnt > 0:
            raise RuntimeError(f"dropping {key!r} while a load reads it")
        self._evictable.discard(key)
        self._free.extend(e.slots)
        self.table.remove(key)

    def reset(self) -> None:
        self.entries.clear()
        self._evictable.clear()
        self._free = list(range(self.num_slots - 1, -1, -1))
        self.table.clear()

    def check(self) -> None:
        """Invariants (tests): every slot is free or held exactly once."""
        held = [s for e in self.entries.values() for s in e.slots]
        assert len(held) == len(set(held)), "a slot is held twice"
        assert not set(held) & set(self._free), "a held slot is also free"
        assert len(held) + len(self._free) == self.num_slots, "slots leaked"
        assert self._evictable == {k for k, e in self.entries.items() if e.ready and e.ref_cnt == 0}
