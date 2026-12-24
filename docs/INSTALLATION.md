# Installation Manual

## Requirements

| Item | Requirement |
|---|---|
| Python | 3.10 or newer |
| Operating system | Linux, macOS or Windows |
| Hardware | Any computer. No GPU is needed: the GPU is modelled in software. |
| Disk | About 2 MB for the code and documentation, 30 MB for the saved results and 6 MB for the real-trace data |
| Python packages | None for the core, simulator, experiments and demo (standard library only). `matplotlib` is needed only to draw figures. |

## Install

```bash
git clone https://github.com/010akku010/adaptive-kv-cache-manager.git
cd adaptive-kv-cache-manager
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"    # "dev" adds matplotlib, ruff and mypy
```

If you only want to run things and not develop, `python -m pip install -e .` is enough
(add `".[plots]"` if you want figures).

## Check that it works

```bash
python -m unittest discover -s tests       # about 1-10 minutes depending on the machine; every test should pass or be skipped
kv-demo --duration 60 --speed 0            # prints a side-by-side replay and a result table
```

Without installing, you can run everything from the repository folder with
`python -m src.demo`, `python -m src.experiment`, and so on.

## Run the checks the project's CI runs

```bash
ruff check src tests
mypy src
python -m unittest discover -s tests
```

## Open the browser demo

Open `docs/demo/index.html` in any modern browser. It is one self-contained file with the
recordings embedded; no server and no internet connection are needed (the page falls back to
system fonts offline). To rebuild it after changing the code:

```bash
python -m src.demo_page
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the repository folder, or install with `pip install -e .`. |
| `matplotlib is required for plotting` | `python -m pip install matplotlib` |
| A test that checks wall-clock time fails on a slow machine | Re-run on an idle machine. The budgets are generous (30 s). |
| `--jobs 2` runs on one process | Your platform lacks the `fork` start method (Windows). The runner falls back to one process automatically. |
| `python: command not found` | Use `python3` instead. |

## Real-trace data

The `real` workload reads the compact files in `data/real/`, which are committed. To rebuild them
from the original datasets (about 700 MB download, checked by SHA-256):

```bash
python scripts/fetch_traces.py
```

## Real-hardware package (optional)

`src/gpu/` (engine, calibration, quality measurement) needs PyTorch and transformers:

```bash
python -m pip install -e ".[gpu]"
python -m unittest tests.test_gpu          # 19 tests; run on CPU with a tiny local model
```

Without these packages the rest of the project works and these 19 tests are skipped. A CUDA GPU
and model weights (downloaded automatically from Hugging Face) are needed for real measurements;
see [`GPU_GUIDE.md`](GPU_GUIDE.md).

## Live dashboard (optional)

```bash
python -m pip install -e ".[live]"           # FastAPI and uvicorn
python -m src.live                           # then open http://127.0.0.1:8000
```

## vLLM plug-in (optional)

Needs a CUDA GPU (a Kaggle T4 is enough) and vLLM 0.34.0, which the extra pins:

```bash
python -m pip install -e ".[vllm]"
python -m unittest tests.test_vllm_worker tests.test_vllm_gpu_policy   # tests needing vLLM or CUDA are skipped without them
```

Installing the package registers the GPU-tier policy as a vLLM plug-in (entry point
`vllm.general_plugins`). [`VLLM.md`](VLLM.md) explains how to run it.

## Docker (optional)

The image holds the simulator, the experiments and the live dashboard (CPU only):

```bash
docker build -t kv-cache-manager .
docker run --rm -p 127.0.0.1:8000:8000 kv-cache-manager      # the live dashboard on http://localhost:8000
```

More commands are in [`USER_MANUAL.md`](USER_MANUAL.md).
