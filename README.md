# Adaptive Multi-Tier KV Cache Manager

A cost-benefit approach to managing the KV cache of LLM serving systems across
GPU memory, CPU memory and compressed storage.

When an LLM generates text it keeps a **KV cache** of everything processed so
far. That cache is large and GPU memory is scarce, so when the GPU fills up a
server must decide, per block of cache, whether to **keep** it, **migrate** it to
CPU memory, **compress** it, or **evict** it (and recompute it later if needed).
Static-threshold systems apply one fixed rule to every block. This project
instead scores each block and chooses the action with the best **Net Utility =
Benefit − Cost**, using recency, frequency, migration cost, compression benefit
and GPU memory pressure.

## Quick start

```bash
python -m pip install -e ".[dev]"          # Python 3.10+; the core needs no packages
kv-demo                                    # terminal demo: baseline vs adaptive engine, side by side
open docs/demo/index.html                  # the same as an interactive page in the browser
python -m unittest discover -s tests       # 218 tests, about 100 s
python -m src.experiment --seeds 3         # event-driven experiment, all workloads
python -m src.analysis results/full_host_starved.json   # paired statistics on saved results
```

Without installing, run the same commands from the repository folder with `python -m src.demo`.

## Documentation

| Document | For |
|---|---|
| [`docs/INSTALLATION.md`](docs/INSTALLATION.md) | Setting up and checking the installation |
| [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md) | Running the demo and experiments, reading results, using the library |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Design, decision pipeline, data flow, platform assumptions |
| [`docs/TEST_REPORT.md`](docs/TEST_REPORT.md) | Test evidence by category, acceptance criteria |
| [`src/README.md`](src/README.md) | Module map, evaluation results and known limitations |

## Status

Complete up to, but not including, integration with a real serving engine: the decision pipeline,
pressure-driven controller, baselines, an event-driven simulator, a millisecond cost model, an
Adaptive Weight Tuner, held-out statistical evaluation, a demo, packaging, CI and documentation.
Still to do: replay of real traces, a quality (accuracy) measurement and vLLM integration, all of which
need a GPU. See [`src/README.md`](src/README.md) for results and their known limitations.
