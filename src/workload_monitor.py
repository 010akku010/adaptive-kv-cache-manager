"""
workload_monitor.py

The Workload Monitor of the Zeroth Review architecture: it watches the
incoming traffic, classifies it as **steady**, **bursty**, **long-context** or
**high-concurrency**, and turns what it sees into the two load-dependent
adjustments the abstract promises ("aggressiveness scaling with GPU
utilisation *and request load*, instead of fixed thresholds").

What it observes
----------------
Only signals a real serving system has, read through the same objects every
policy already receives (``signals.Signals``, the clock, the metadata
collector and the memory tracker):

* the cumulative request counter, sampled into one-second bins -> arrival rate
  over a long and a short window, and the *index of dispersion* of the bin
  counts (variance / mean; 1 for Poisson arrivals, far above 1 for bursts);
* the cumulative block-read counter -> blocks read per request, i.e. how long
  the conversations being served are;
* the blocks pinned by running requests -> the share of GPU memory that no
  policy may touch right now (the concurrency signal).

The four classes (dimensionless rules, checked in this order)
------------------------------------------------------------
* ``high_concurrency`` -- at some point in the window, running requests pinned
  at least ``concurrency_share`` of the GPU. Pinned memory cannot be shed, so
  this is the state in which new blocks fail to fit ("OOM" in the simulator).
* ``bursty``           -- index of dispersion >= ``burst_dispersion``.
* ``long_context``     -- the mean read set of a request is at least
  ``long_context_share`` of the GPU.
* ``steady``           -- none of the above.

Every rule compares a ratio with a fixed number, so the class means the same
thing whatever the GPU size or model. The label is reported (decision feed,
dashboard, tuner-style history) and explains *why* the adjustments below move.

What it changes (each can be switched off for the ablation study)
-----------------------------------------------------------------
1. **Recency emphasis under surges** (``adapt_recency``, off by default). The frequency score
   is long-run popularity; when the arrival rate jumps, the blocks about to be
   read are the recently touched ones, not the historically popular ones. The
   frequency weight is divided by the surge ratio (short-window rate over
   long-window rate, clamped to [1, ``max_surge``]), so the importance score
   leans on recency while a burst lasts and returns to its configured weights
   when traffic settles. This targets the engine's known weakness on bursty
   traffic, where plain LRU reacted faster.
2. **Concurrency headroom** (``adapt_headroom``, off by default). When running requests pin a
   large share of the GPU, a newly arriving request finds no unpinned block to
   shed and its blocks cannot be cached. The monitor therefore asks the
   controller to start shedding earlier and keep more memory free:
   ``headroom = headroom_gain x (peak pinned share in the window - quiet_pinned_share)``,
   clamped to [0, ``max_headroom``], which lowers both watermarks by that
   amount (see ``ControllerConfig.headroom``). With little concurrency the
   headroom is 0 and the controller behaves exactly as before.

What the experiments showed (tuning seeds 100-102, both regimes)
-----------------------------------------------------------------
The classification matches the workloads (uniform -> steady, bursty and the
real BurstGPT replay -> bursty, long_context -> long_context, with
high-concurrency peaks in all three), but neither adjustment lowered latency:

* Recency emphasis changed mean TTFT by at most a few ms either way.
* Headroom made it clearly worse (first measured on an earlier code version,
  host-starved: bursty 58.8 -> 78.9 ms,
  long_context 269.6 -> 323.8 ms) and multiplied the blocks that could not
  be cached. The explanation drawn then (not re-measured on the current code): shedding earlier means shedding at lower GPU pressure, where the
  memory price is low and the engine prefers MIGRATE to COMPRESS; fewer
  compressed blocks leave pinned working sets larger, so more new blocks fail
  to fit. Under concurrency, compression -- not free headroom -- is what helps.
  Re-run on the current code with the fixed-price compress-and-migrate policy
  (results/monitor/ablation.txt): headroom bursty 42.9 -> 52.5 ms, long_context
  235.2 -> 272.1 ms; recency emphasis within 2 ms.

Both adjustments therefore default to OFF and are kept as ablations; the
monitor itself (classification, history) stays on wherever it is attached.

Design rules shared with the tuner: deterministic, bounded, every step logged
in ``history`` with a stated reason, and only deployable signals observed.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

from src.clock import Clock
from src.controller import ControllerConfig
from src.importance_engine import AdaptiveImportanceEngine
from src.memory_tracker import MemoryTracker
from src.metadata_collector import MetadataCollector, Tier
from src.signals import Signals

STEADY = "steady"
BURSTY = "bursty"
LONG_CONTEXT = "long_context"
HIGH_CONCURRENCY = "high_concurrency"
WORKLOAD_CLASSES = (STEADY, BURSTY, LONG_CONTEXT, HIGH_CONCURRENCY)


@dataclass
class MonitorConfig:
    bin_s: float = 1.0  # width of one arrival-count bin
    long_window_s: float = 60.0  # rates, dispersion, blocks per request
    short_window_s: float = 5.0  # "right now" rate for the surge ratio
    pinned_window_s: float = 10.0  # how long a pinned-memory peak is remembered
    sample_interval_s: float = 0.1  # pinned memory is sampled at most this often
    min_requests: int = 20  # below this the window has too little data to classify

    # Classification thresholds (dimensionless).
    concurrency_share: float = 0.5
    burst_dispersion: float = 3.0
    long_context_share: float = 0.08

    # Both adjustments are OFF by default: on tuning seeds 100-102 neither lowered
    # latency and the headroom rule raised it (see the module docstring).
    # 1. Recency emphasis.
    adapt_recency: bool = False
    max_surge: float = 4.0

    # 2. Concurrency headroom.
    adapt_headroom: bool = False
    quiet_pinned_share: float = 0.2
    headroom_gain: float = 0.5
    max_headroom: float = 0.2

    def __post_init__(self) -> None:
        if self.bin_s <= 0 or self.short_window_s < self.bin_s or self.long_window_s < self.short_window_s:
            raise ValueError("require 0 < bin_s <= short_window_s <= long_window_s")
        if self.pinned_window_s <= 0 or self.sample_interval_s <= 0:
            raise ValueError("pinned_window_s and sample_interval_s must be positive")
        if not 0.0 < self.concurrency_share <= 1.0 or not 0.0 < self.long_context_share <= 1.0:
            raise ValueError("share thresholds must be in (0, 1]")
        if self.burst_dispersion <= 1.0:
            raise ValueError("burst_dispersion must be > 1 (1 is the Poisson value)")
        if self.max_surge < 1.0:
            raise ValueError("max_surge must be >= 1")
        if not 0.0 <= self.quiet_pinned_share < 1.0 or self.headroom_gain < 0.0:
            raise ValueError("require 0 <= quiet_pinned_share < 1 and headroom_gain >= 0")
        if not 0.0 <= self.max_headroom < 1.0:
            raise ValueError("max_headroom must be in [0, 1)")


@dataclass(frozen=True)
class WorkloadState:
    """What the monitor currently believes about the traffic."""

    time_s: float
    label: str
    rate_long: float  # requests per second over the long window
    rate_short: float  # requests per second over the short window
    surge: float  # rate_short / rate_long, clamped to [1, max_surge]
    dispersion: float  # variance / mean of per-bin request counts
    blocks_per_request: float  # block reads per request over the long window
    context_share: float  # mean read set of a request / GPU capacity
    pinned_share: float  # share of GPU memory pinned right now
    pinned_peak: float  # highest pinned share in the pinned window


@dataclass(frozen=True)
class MonitorRecord:
    """One change in the monitor's label or adjustments (for plots and the decision feed)."""

    state: WorkloadState
    frequency_weight: float
    headroom: float
    reasons: Tuple[str, ...] = ()


@dataclass
class WorkloadMonitor:
    """Classifies traffic and adjusts the engine (see module docstring)."""

    signals: Signals
    clock: Clock
    collector: MetadataCollector
    tracker: MemoryTracker
    engine: Optional[AdaptiveImportanceEngine] = None
    controller_config: Optional[ControllerConfig] = None
    config: MonitorConfig = field(default_factory=MonitorConfig)
    history: List[MonitorRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        cfg = self.config
        n_long = int(round(cfg.long_window_s / cfg.bin_s))
        self._bins: Deque[Tuple[int, int]] = deque(maxlen=n_long)  # (requests, accesses) per bin
        self._bin_start: Optional[float] = None
        self._bin_requests0 = 0
        self._bin_accesses0 = 0
        self._pinned: Deque[Tuple[float, float]] = deque()  # (time, pinned share)
        self._last_sample: Optional[float] = None
        self._base_frequency = self.engine.weights.frequency if self.engine is not None else 0.0
        self.state = WorkloadState(0.0, STEADY, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)

    # ------------------------------------------------------------------

    def observe(self) -> WorkloadState:
        """Sample the signals; re-classify and adjust once per completed bin."""
        cfg, now = self.config, self.clock.now()
        if self._bin_start is None:
            self._bin_start = now
            self._bin_requests0, self._bin_accesses0 = self.signals.requests, self.signals.accesses

        if self._last_sample is None or now - self._last_sample >= cfg.sample_interval_s:
            self._last_sample = now
            self._sample_pinned(now)

        closed = False
        while now - self._bin_start >= cfg.bin_s:
            # Counts since the previous boundary go to the first closed bin;
            # bins with no observation in between (idle gaps) are empty.
            req, acc = self.signals.requests, self.signals.accesses
            self._bins.append((req - self._bin_requests0, acc - self._bin_accesses0))
            self._bin_requests0, self._bin_accesses0 = req, acc
            self._bin_start += cfg.bin_s
            closed = True
        if closed:
            self._update(now)
        return self.state

    # ------------------------------------------------------------------

    def _sample_pinned(self, now: float) -> None:
        capacity = self.tracker.gpu.capacity_mb
        pinned_mb = sum(b.size_mb for b in self.collector.blocks_in_tier(Tier.GPU) if b.pinned)
        self._pinned.append((now, pinned_mb / capacity if capacity > 0 else 0.0))
        horizon = now - self.config.pinned_window_s
        while self._pinned and self._pinned[0][0] < horizon:
            self._pinned.popleft()

    def _update(self, now: float) -> None:
        cfg = self.config
        counts = [r for r, _ in self._bins]
        requests = sum(counts)
        reads = sum(a for _, a in self._bins)
        n_short = int(round(cfg.short_window_s / cfg.bin_s))

        rate_long = requests / (len(counts) * cfg.bin_s)
        recent = counts[-n_short:]
        rate_short = sum(recent) / (len(recent) * cfg.bin_s)
        surge = min(cfg.max_surge, max(1.0, rate_short / rate_long)) if rate_long > 0 else 1.0
        mean = statistics.fmean(counts)
        dispersion = statistics.pvariance(counts) / mean if mean > 0 and len(counts) > 1 else 1.0
        blocks_per_request = reads / requests if requests else 0.0
        capacity = self.tracker.gpu.capacity_mb
        block_mb = self._typical_block_mb()
        context_share = blocks_per_request * block_mb / capacity if capacity > 0 else 0.0
        pinned_now = self._pinned[-1][1] if self._pinned else 0.0
        pinned_peak = max((s for _, s in self._pinned), default=0.0)

        label = self.state.label
        if requests >= cfg.min_requests:
            if pinned_peak >= cfg.concurrency_share:
                label = HIGH_CONCURRENCY
            elif dispersion >= cfg.burst_dispersion:
                label = BURSTY
            elif context_share >= cfg.long_context_share:
                label = LONG_CONTEXT
            else:
                label = STEADY

        previous = self.state
        self.state = WorkloadState(
            now, label, rate_long, rate_short, surge, dispersion,
            blocks_per_request, context_share, pinned_now, pinned_peak,
        )

        reasons: List[str] = []
        if label != previous.label:
            reasons.append(f"traffic {previous.label} -> {label}")
        self._adjust(reasons)
        if reasons:
            self.history.append(MonitorRecord(
                self.state,
                self.engine.weights.frequency if self.engine is not None else 0.0,
                self.controller_config.headroom if self.controller_config is not None else 0.0,
                tuple(reasons),
            ))

    def _adjust(self, reasons: List[str]) -> None:
        cfg, st = self.config, self.state
        if cfg.adapt_recency and self.engine is not None:
            old = self.engine.weights.frequency
            new = self._base_frequency / st.surge
            if abs(new - old) > 0.01 * max(self._base_frequency, 1e-9):
                self.engine.weights.frequency = new
                reasons.append(f"frequency weight {old:.2f}->{new:.2f} (arrival surge x{st.surge:.1f})")
        if cfg.adapt_headroom and self.controller_config is not None:
            old = self.controller_config.headroom
            new = min(cfg.max_headroom, max(0.0, cfg.headroom_gain * (st.pinned_peak - cfg.quiet_pinned_share)))
            if abs(new - old) > 0.005:
                self.controller_config.headroom = new
                reasons.append(f"headroom {old:.2f}->{new:.2f} (peak pinned share {st.pinned_peak:.2f})")

    def _typical_block_mb(self) -> float:
        """Size of a full-precision block, read from any block the collector knows."""
        for block in self.collector.all_blocks():
            if not block.compressed:
                return block.size_mb
        return 0.0
