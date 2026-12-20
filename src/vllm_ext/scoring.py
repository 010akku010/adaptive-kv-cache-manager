"""
scoring.py -- the decision engine's view of vLLM's offloaded blocks (no vLLM import).

vLLM identifies an offloaded block by an opaque key (block hash + KV group) and
reports, per request, the keys it touched and their token positions. This
module mirrors each key as a ``KVBlock`` so that the unchanged
``MsImportanceEngine`` (recency, frequency, migration cost, compression
benefit, memory pressure) can price it, and adds the one thing vLLM's prefix
cache needs that our own engines did not: **position awareness**.

vLLM reuses a conversation's cache only as a prefix. If block *k* of a chain is
gone, blocks *k+1, k+2, ...* can no longer be found by the next request and are
dead weight. So:

* within a chain, the tail is always a better victim than the head (ties are
  broken by position, tail first);
* when a block is dropped, the blocks after it in the same chain are marked
  dead and become the first victims.

A *chain* is the request that last touched a block (its token positions are
known from vLLM's ``ReqContext``). Shared prefixes, such as a common system
prompt, belong to whichever request touched them last, and their high access
count keeps them resident.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Sequence, Set

from src.clock import Clock
from src.costmodel import CostModel, MsImportanceEngine, MsParams
from src.hardware import ServingProfile
from src.metadata_collector import KVBlock, Tier

Key = Hashable


class _WallClock(Clock):
    """Monotonic seconds; vLLM runs in real time."""

    def now(self) -> float:
        return time.monotonic()


@dataclass
class _Entry:
    block: KVBlock
    position: int = -1  # end-token position in its chain, -1 if unknown
    chain: int = 0  # rank of the request that last touched it
    dead: bool = False  # a block before it in its chain was dropped


@dataclass
class TableStats:
    victims: int = 0
    dead_victims: int = 0
    rescoring_passes: int = 0
    scored_blocks: int = 0


@dataclass
class BlockTable:
    """
    Metadata for every block on the offload tier, and the victim choice.

    ``block_mb`` is the size of one offloaded block; ``profile`` supplies the
    recomputation and transfer costs (use a calibrated T4 profile).
    """

    profile: ServingProfile
    block_tokens: int = 16
    params: MsParams = field(default_factory=MsParams)
    clock: Clock = field(default_factory=_WallClock)
    # The ranking changes only as blocks age, so it is rebuilt at most this often;
    # between rebuilds victims come off the cached order.
    rescore_interval_s: float = 0.25
    cpu_utilization: Optional[Callable[[], float]] = None
    # Host slots a block occupies (stage 2: an int8 block takes one, a full one two). When set,
    # the ranking is by expected delay per slot freed; None = every block the same size.
    size_of: Optional[Callable[[Key], int]] = None

    def __post_init__(self) -> None:
        self.cost_model = CostModel(self.profile, self.block_tokens)
        self.engine = MsImportanceEngine(
            self.cost_model, params=self.params, clock=self.clock, cpu_utilization=self.cpu_utilization,
        )
        self.entries: Dict[Key, _Entry] = {}
        self._chains: Dict[int, Dict[int, Key]] = {}  # chain -> position -> key
        self._order: List[Key] = []
        self._order_time = float("-inf")
        self._next_chain = 0
        self.stats = TableStats()

    # ------------------------------------------------------------------ chains
    def new_chain(self) -> int:
        self._next_chain += 1
        return self._next_chain

    def _set_chain(self, key: Key, entry: _Entry, chain: int, position: Optional[int]) -> None:
        old = self._chains.get(entry.chain)
        if old is not None and old.get(entry.position) == key:
            del old[entry.position]
            if not old:
                del self._chains[entry.chain]
        entry.chain = chain
        if position is not None:
            entry.position = position
        self._chains.setdefault(chain, {})[entry.position] = key

    # ------------------------------------------------------------------ updates
    def add(self, key: Key, chain: int, position: Optional[int]) -> None:
        """A block was stored on the offload tier."""
        now = self.clock.now()
        mb = self.cost_model.block_mb
        block = KVBlock(
            block_id=str(key), size_mb=mb, created_at=now, last_access=now, access_count=1,
            location=Tier.CPU, migration_cost_ms=self.profile.transfer_ms(mb),
            compression_benefit_mb=mb * self.profile.compression_savings,
        )
        entry = _Entry(block=block)
        self.entries[key] = entry
        self._set_chain(key, entry, chain, position)

    def touch(self, keys: Iterable[Key], chain: int, positions: Callable[[Key], Optional[int]],
              count: bool = True) -> None:
        """A request used these blocks (``count``: as a reuse, not only as its own insertion)."""
        now = self.clock.now()
        for key in keys:
            entry = self.entries.get(key)
            if entry is None:
                continue
            entry.block.last_access = now
            if count:
                entry.block.access_count += 1
            entry.dead = False
            self._set_chain(key, entry, chain, positions(key))

    def remove(self, key: Key) -> None:
        entry = self.entries.pop(key, None)
        if entry is None:
            return
        chain = self._chains.get(entry.chain)
        if chain is not None and chain.get(entry.position) == key:
            del chain[entry.position]
            if not chain:
                del self._chains[entry.chain]

    def clear(self) -> None:
        self.entries.clear()
        self._chains.clear()
        self._order = []
        self._order_time = float("-inf")

    # ------------------------------------------------------------------ scoring
    def eviction_cost_ms(self, key: Key) -> float:
        """Expected delay (ms) that dropping this block causes: expected reads x recompute time."""
        entry = self.entries[key]
        if entry.dead:
            return 0.0
        return self.engine.expected_reads(entry.block) * self.cost_model.recompute_ms(entry.block)

    def _rescore(self) -> None:
        now = self.clock.now()
        if now - self._order_time < self.rescore_interval_s and self._order:
            return
        size_of = self.size_of
        scored = [(self.eviction_cost_ms(k) / (size_of(k) if size_of else 1), -e.position, k)
                  for k, e in self.entries.items()]
        scored.sort(key=lambda t: (t[0], t[1]))
        self._order = [k for _, _, k in scored]
        self._order_time = now
        self.stats.rescoring_passes += 1
        self.stats.scored_blocks += len(scored)

    def _kill_successors(self, key: Key) -> None:
        entry = self.entries[key]
        for pos, other in self._chains.get(entry.chain, {}).items():
            if pos > entry.position and other != key:
                self.entries[other].dead = True

    def victims(self, n: int, evictable: Set[Key], protected: Set[Key]) -> Optional[List[Key]]:
        """
        Choose exactly ``n`` blocks to drop, cheapest expected delay first; None if impossible.
        Dead blocks go first; then the cached ranking. Does not remove them (the caller does).
        """
        if n <= 0:
            return []
        candidates = [k for k in evictable if k not in protected]
        if len(candidates) < n:
            return None
        chosen: List[Key] = [k for k in candidates if self.entries[k].dead][:n]
        if len(chosen) < n:
            self._rescore()
            taken = set(chosen)
            for key in self._order:
                if len(chosen) == n:
                    break
                if key in taken or key not in evictable or key in protected or key not in self.entries:
                    continue
                chosen.append(key)
                taken.add(key)
            if len(chosen) < n:  # the cached order missed newly added blocks
                self._order_time = float("-inf")
                self._rescore()
                for key in self._order:
                    if len(chosen) == n:
                        break
                    if key not in taken and key in evictable and key not in protected:
                        chosen.append(key)
                        taken.add(key)
            if len(chosen) < n:
                return None
        for key in chosen:
            self.stats.victims += 1
            if self.entries[key].dead:
                self.stats.dead_victims += 1
            else:
                self._kill_successors(key)
        return chosen

    def victims_for_slots(self, slots_needed: int, evictable: Set[Key], protected: Set[Key]) -> Optional[List[Key]]:
        """
        Blocks to drop so that at least ``slots_needed`` host slots come free (stage 2,
        variable-size blocks; ``size_of`` gives each block's slots). Dead blocks first, then
        cheapest expected delay per slot. None if the evictable blocks cannot free enough.
        Does not remove them (the caller does).
        """
        if slots_needed <= 0:
            return []
        size_of = self.size_of or (lambda _k: 1)
        candidates = [k for k in evictable if k not in protected and k in self.entries]
        if sum(size_of(k) for k in candidates) < slots_needed:
            return None
        chosen: List[Key] = []
        taken: Set[Key] = set()
        freed = 0
        for key in candidates:
            if freed >= slots_needed:
                break
            if self.entries[key].dead:
                chosen.append(key)
                taken.add(key)
                freed += size_of(key)
        if freed < slots_needed:
            for attempt in range(2):
                self._rescore()
                for key in self._order:
                    if freed >= slots_needed:
                        break
                    if key in taken or key not in evictable or key in protected or key not in self.entries:
                        continue
                    chosen.append(key)
                    taken.add(key)
                    freed += size_of(key)
                if freed >= slots_needed:
                    break
                self._order_time = float("-inf")  # the cached order missed newly added blocks
        if freed < slots_needed:
            return None
        for key in chosen:
            self.stats.victims += 1
            if self.entries[key].dead:
                self.stats.dead_victims += 1
            else:
                self._kill_successors(key)
        return chosen


def order_by_position(keys: Sequence[Key], positions: Callable[[Key], Optional[int]]) -> List[Key]:
    """Keys sorted head to tail where positions are known (unknown ones keep their order, at the end)."""
    known = [k for k in keys if positions(k) is not None]
    unknown = [k for k in keys if positions(k) is None]
    return sorted(known, key=lambda k: positions(k)) + unknown
