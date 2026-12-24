"""
realtrace.py

Replay of real traffic: builds a simulator ``Trace`` from two public datasets,
because no single public trace has everything the simulator needs.

* **ShareGPT** (real ChatGPT conversations) gives the *conversation
  structure*: how many turns a conversation has and how many tokens each
  user prompt and each assistant reply contains. It has no timestamps.
* **BurstGPT** (real Azure OpenAI request log, Wang et al., KDD 2025, CC-BY-4.0)
  gives the *arrival process*: when requests arrive, including its real
  bursts and lulls. It has no conversation ids, so it cannot say which
  requests reuse which context.

How a replay trace is built
---------------------------
1. A window of BurstGPT timestamps is chosen (its start depends on the seed,
   so different seeds replay different real periods). The window is time-
   scaled so the mean rate equals ``target_rate``: the *shape* of the traffic
   (burstiness, lulls) is kept, the absolute load is set to match the
   synthetic workloads and the modelled GPU.
2. ShareGPT conversations are shuffled (seeded) and fed into
   ``max_active_sessions`` session slots. Each arrival picks a random slot:
   an empty slot starts the next conversation (its first turn), an occupied
   slot sends that conversation's next turn. A slot whose conversation was
   used less than ``min_think_time_s`` ago is skipped where possible, so a
   user does not send a new turn before reading the last reply.
3. Each turn's context growth is the previous reply plus the new prompt,
   converted to KV blocks of ``block_tokens`` tokens. The simulator stores
   the reply's part when decoding ends (see eventsim.py), so a turn reads
   the previous reply from the cache and prefills only its prompt.

What is real and what is modelled (state this in the report)
------------------------------------------------------------
Real: turn counts, prompt/reply lengths, arrival timing pattern.
Modelled: which session an arrival belongs to (uniform over active
sessions), the think-time rule, the time scaling, and token counts, which
are estimated as ``characters / chars_per_token`` unless a tokenizer is
supplied. Contexts longer than ``max_context_blocks`` are truncated.

Data preparation
----------------
The raw files are large and are not committed. ``scripts/fetch_traces.py``
downloads them and writes compact, text-free derived files to
``data/real/`` that this module reads::

    python scripts/fetch_traces.py
    python -m src.experiment --workloads real --seeds 5
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import os
import random
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import IO, Callable, Iterable, List, Optional, Sequence, Tuple

from src.trace import Request, Trace, WorkloadConfig

CHARS_PER_TOKEN = 4.0  # common rule of thumb for English BPE tokenizers

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "real")
SHAREGPT_FILE = "sharegpt_turns.json.gz"
BURSTGPT_FILE = "burstgpt_arrivals.csv.gz"

Turn = Tuple[int, int]  # (prompt_tokens, reply_tokens)
Conversation = List[Turn]


@dataclass(frozen=True)
class Arrival:
    time_s: float
    request_tokens: int
    response_tokens: int


# ---------------------------------------------------------------------------
# Raw dataset parsing
# ---------------------------------------------------------------------------

def _open_text(path: str) -> IO[str]:
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8")
    return open(path, encoding="utf-8")


def estimate_tokens(text: str, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    return max(1, math.ceil(len(text) / chars_per_token))


def parse_sharegpt(
    records: Iterable[dict],
    count_tokens: Callable[[str], int] = estimate_tokens,
) -> List[Conversation]:
    """
    Turn raw ShareGPT records into conversations of (prompt, reply) token counts.

    The widely used ``*_cleaned_split`` release cuts long conversations into
    consecutive records ``<id>_0, <id>_1, ...``; those parts are joined back
    into one conversation first. A turn is a user message followed by an
    assistant message. Leading assistant/system messages are skipped,
    consecutive user messages are merged, and a trailing user message without
    a reply is dropped. Conversations with no complete turn are dropped.
    """
    merged: dict = {}
    for rec in records:
        rid = str(rec.get("id", len(merged)))
        base, _, part = rid.rpartition("_")
        key = base if base and part.isdigit() else rid
        merged.setdefault(key, []).extend(rec.get("conversations") or [])

    out: List[Conversation] = []
    for messages in merged.values():
        turns: Conversation = []
        prompt: Optional[int] = None
        for msg in messages:
            role = msg.get("from")
            n = count_tokens(msg.get("value") or "")
            if role in ("human", "user"):
                prompt = n if prompt is None else prompt + n
            elif role in ("gpt", "chatgpt", "assistant") and prompt is not None:
                turns.append((prompt, n))
                prompt = None
        if turns:
            out.append(turns)
    return out


def parse_burstgpt(
    rows: Iterable[dict],
    model: Optional[str] = None,
    log_type: Optional[str] = None,
) -> List[Arrival]:
    """
    Turn raw BurstGPT CSV rows into sorted arrivals.

    Rows with zero response tokens are failed requests and are dropped.
    ``model`` / ``log_type`` optionally keep only e.g. "ChatGPT" /
    "Conversation log".
    """
    out: List[Arrival] = []
    for row in rows:
        if model is not None and row.get("Model") != model:
            continue
        if log_type is not None and row.get("Log Type") != log_type:
            continue
        resp = int(float(row["Response tokens"]))
        if resp <= 0:
            continue
        out.append(Arrival(float(row["Timestamp"]), int(float(row["Request tokens"])), resp))
    out.sort(key=lambda a: a.time_s)
    return out


# ---------------------------------------------------------------------------
# Compact derived files (what is committed / read by the experiments)
# ---------------------------------------------------------------------------

def write_conversations(path: str, conversations: Sequence[Conversation], source: str) -> None:
    payload = {
        "source": source,
        "token_estimate": f"characters / {CHARS_PER_TOKEN:g}",
        "conversations": [[list(t) for t in c] for c in conversations],
    }
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))


def read_conversations(path: str) -> List[Conversation]:
    with _open_text(path) as fh:
        payload = json.load(fh)
    return [[(int(p), int(r)) for p, r in conv] for conv in payload["conversations"]]


def write_arrivals(path: str, arrivals: Sequence[Arrival]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time_s", "request_tokens", "response_tokens"])
        for a in arrivals:
            w.writerow([f"{a.time_s:g}", a.request_tokens, a.response_tokens])


def read_arrivals(path: str) -> List[Arrival]:
    with _open_text(path) as fh:
        return [
            Arrival(float(r["time_s"]), int(r["request_tokens"]), int(r["response_tokens"]))
            for r in csv.DictReader(fh)
        ]


@lru_cache(maxsize=4)
def _cached_conversations(path: str) -> Tuple[Conversation, ...]:
    return tuple(read_conversations(path))


@lru_cache(maxsize=4)
def _cached_arrival_times(path: str) -> Tuple[float, ...]:
    return tuple(a.time_s for a in read_arrivals(path))


# ---------------------------------------------------------------------------
# Building a replay trace
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReplayConfig:
    """A real-data workload. Same role as ``WorkloadConfig`` for synthetic ones."""

    name: str = "real"
    data_dir: str = DEFAULT_DATA_DIR
    duration_s: float = 400.0
    # Load is set so the replay stresses the modelled GPU as much as the synthetic workloads do:
    # real replies are ~5x longer (~330 vs 64 tokens), so contexts grow far faster. At 2 req/s
    # over 80 sessions the KV of conversations touched in the last minute averages ~3.2 GB over time and
    # ~3.6 GB over arrivals (seeds 0-4, scripts/working_set.py), comparable to the "zipf" workload's ~3.1 GB, and the mean gap between turns of one conversation
    # (80 / 2 = 40 s) equals the synthetic one (200 / 5). At 5 req/s / 200 sessions it is ~7 GB,
    # every policy recomputes >90% of reads and the comparison says nothing.
    target_rate: float = 2.0  # mean requests/s after time scaling
    max_active_sessions: int = 80  # concurrent conversations
    min_think_time_s: float = 5.0
    block_tokens: int = 16
    max_context_blocks: int = 512
    max_output_tokens: int = 2048
    seed: int = 0

    def with_seed(self, seed: int) -> "ReplayConfig":
        return replace(self, seed=seed)

    @property
    def sharegpt_path(self) -> str:
        return os.path.join(self.data_dir, SHAREGPT_FILE)

    @property
    def burstgpt_path(self) -> str:
        return os.path.join(self.data_dir, BURSTGPT_FILE)


def scaled_window(times: Sequence[float], cfg: ReplayConfig, rng: random.Random) -> List[float]:
    """
    Pick a window of real arrival times and rescale it to ``cfg.duration_s``.

    The window holds ``target_rate * duration_s`` consecutive arrivals, so the
    mean rate matches the target exactly while the gaps between arrivals keep
    the real trace's relative pattern. BurstGPT logs whole seconds, so each
    arrival is first spread uniformly within its logged second (seeded).
    """
    n = max(1, round(cfg.target_rate * cfg.duration_s))
    if len(times) < n + 1:
        raise ValueError(f"arrival trace has {len(times)} requests; need at least {n + 1}")
    start = rng.randrange(0, len(times) - n)
    window = sorted(t + rng.random() for t in times[start:start + n + 1])
    span = window[-1] - window[0]
    if span <= 0:
        raise ValueError("arrival window has zero length")
    scale = cfg.duration_s / span
    return [(t - window[0]) * scale for t in window[:n]]


def build_replay_trace(
    cfg: ReplayConfig,
    conversations: Optional[Sequence[Conversation]] = None,
    arrival_times: Optional[Sequence[float]] = None,
) -> Trace:
    """Build a deterministic trace (same config + seed -> same trace) from real data."""
    if conversations is None:
        conversations = _cached_conversations(cfg.sharegpt_path)
    if arrival_times is None:
        arrival_times = _cached_arrival_times(cfg.burstgpt_path)
    if not conversations:
        raise ValueError("no conversations to replay")

    rng = random.Random(cfg.seed)
    times = scaled_window(arrival_times, cfg, rng)
    order = list(range(len(conversations)))
    rng.shuffle(order)
    next_conv = 0

    bt = cfg.block_tokens
    slots: List[Optional[int]] = [None] * cfg.max_active_sessions  # slot -> context id
    turn_idx: List[int] = []  # per context id: next turn to send
    tokens: List[int] = []  # per context id: tokens in the context so far
    last_used: List[float] = []
    convs: List[Conversation] = []
    initial_blocks: List[int] = []
    requests: List[Request] = []

    def blocks(n_tokens: int) -> int:
        return min(cfg.max_context_blocks, max(1, math.ceil(n_tokens / bt)))

    for t in times:
        slot = rng.randrange(cfg.max_active_sessions)
        for _ in range(8):  # prefer a slot whose user has had time to read the last reply
            ctx = slots[slot]
            if ctx is None or t - last_used[ctx] >= cfg.min_think_time_s:
                break
            slot = rng.randrange(cfg.max_active_sessions)

        ctx = slots[slot]
        if ctx is None:  # start the next real conversation in this slot
            conv = conversations[order[next_conv % len(order)]]
            next_conv += 1
            ctx = len(convs)
            convs.append(conv)
            prompt, reply = conv[0]
            tokens.append(prompt)
            initial_blocks.append(blocks(prompt))
            turn_idx.append(1)
            last_used.append(t)
            new_blocks = 0
        else:
            conv = convs[ctx]
            prompt, reply = conv[turn_idx[ctx]]
            before = blocks(tokens[ctx])
            # The previous reply and the new prompt both join the context.
            tokens[ctx] += conv[turn_idx[ctx] - 1][1] + prompt
            new_blocks = blocks(tokens[ctx]) - before
            turn_idx[ctx] += 1
            last_used[ctx] = t

        requests.append(Request(len(requests), t, ctx, new_blocks, min(reply, cfg.max_output_tokens)))
        slots[slot] = ctx if turn_idx[ctx] < len(convs[ctx]) else None

    workload = WorkloadConfig(
        name=cfg.name,
        duration_s=cfg.duration_s,
        arrival_rate=cfg.target_rate,
        arrival="replay",
        num_contexts=len(convs),
        max_context_blocks=cfg.max_context_blocks,
        seed=cfg.seed,
    )
    return Trace(config=workload, requests=requests, initial_blocks=initial_blocks,
                 growth_includes_reply=True)


def replay_data_available(cfg: Optional[ReplayConfig] = None) -> bool:
    cfg = cfg or ReplayConfig()
    return os.path.exists(cfg.sharegpt_path) and os.path.exists(cfg.burstgpt_path)


REAL_WORKLOAD = ReplayConfig()
