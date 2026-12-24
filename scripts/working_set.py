"""Average KV working set of a workload: the KV of conversations touched in the last minute.

Block counts follow the simulator's rules (src/eventsim.py): each conversation is capped at
``max_context_blocks``; on real-data replays a turn prefills only its new prompt and its reply's KV
joins the conversation when decoding ends (``reply_kv_on_decode``), while synthetic traces add
``new_blocks`` per request. The decode end is taken as arrival + reply tokens x decode time (TTFT
is ignored, a few ms against seconds of decoding). Averaged over seeds 0-4, either over time
(sampled once a second from 60 s on) or over request arrivals after 60 s (what requests see;
bursts weigh more), with the assumed model's block size (Llama-3.2-1B, 16-token blocks).

    python scripts/working_set.py
"""
import heapq
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.eventsim import SimConfig  # noqa: E402
from src.experiment import ALL_WORKLOADS, build_trace  # noqa: E402
from src.hardware import T4_LLAMA_3_2_1B  # noqa: E402

BLOCK_TOKENS = 16
BLOCK_MB = T4_LLAMA_3_2_1B.block_size_mb(BLOCK_TOKENS)


def _blocks(tokens: int, cap: int) -> int:
    return min(cap, -(-tokens // BLOCK_TOKENS))


def working_set_gb(name: str, seeds=range(5), window_s: float = 60.0, per_arrival: bool = False) -> float:
    decode_s = T4_LLAMA_3_2_1B.decode_ms_per_token / 1000.0
    assert SimConfig().reply_kv_on_decode, "the script mirrors the default simulator setting"
    samples = []
    for seed in seeds:
        trace = build_trace(ALL_WORKLOADS[name].with_seed(seed))
        cap = trace.config.max_context_blocks
        requests = sorted(trace.requests, key=lambda r: r.time_s)
        end = int(max(r.time_s for r in requests))
        times = [r.time_s for r in requests if r.time_s >= window_s] if per_arrival else range(int(window_s), end + 1)
        blocks: dict = {}       # context id -> blocks held
        tokens: dict = {}       # context id -> tokens (real replays)
        last_reply: dict = {}   # context id -> tokens of the last reply that joined
        pending: dict = {}      # context id -> request id of the reply still decoding
        replies: list = []      # heap of (decode end, request id, context id, reply tokens)
        last_seen: dict = {}
        i = 0

        def finish(rid: int) -> None:
            for k, (t_end, r_id, c, out) in enumerate(replies):
                if r_id == rid:
                    replies.pop(k)
                    heapq.heapify(replies)
                    if pending.get(c) == rid:
                        del pending[c]
                    tokens[c] += out
                    last_reply[c] = out
                    blocks[c] = max(blocks[c], _blocks(tokens[c], cap))
                    return

        for t in times:
            while True:
                next_req = requests[i].time_s if i < len(requests) else float("inf")
                next_end = replies[0][0] if (trace.growth_includes_reply and replies) else float("inf")
                if min(next_req, next_end) > t:
                    break
                if next_end <= next_req:
                    finish(replies[0][1])
                    continue
                r = requests[i]
                c = r.context_id
                i += 1
                if trace.growth_includes_reply:
                    if c in pending:  # the user read the previous reply: it is in the context
                        finish(pending[c])
                    if c not in tokens:
                        tokens[c] = (trace.initial_blocks[c] + r.new_blocks) * BLOCK_TOKENS
                        last_reply[c] = 0
                        blocks[c] = 0
                    else:
                        tokens[c] += max(1, r.new_blocks * BLOCK_TOKENS - last_reply[c])
                    blocks[c] = max(blocks[c], _blocks(tokens[c], cap))
                    heapq.heappush(replies, (r.time_s + r.output_tokens * decode_s, r.request_id, c, r.output_tokens))
                    pending[c] = r.request_id
                else:
                    if c not in blocks:
                        blocks[c] = trace.initial_blocks[c]
                    blocks[c] += max(0, min(r.new_blocks, cap - blocks[c]))
                last_seen[c] = r.time_s
            samples.append(sum(blocks[c] for c, seen in last_seen.items() if seen >= t - window_s) * BLOCK_MB / 1000)
    return statistics.fmean(samples)


if __name__ == "__main__":
    for name in ("real", "zipf"):
        print(f"{name:5s} over time {working_set_gb(name):.2f} GB, "
              f"over arrivals {working_set_gb(name, per_arrival=True):.2f} GB")
