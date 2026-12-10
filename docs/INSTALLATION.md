# Installation Manual

## Requirements

| Item | Requirement |
|---|---|
| Python | 3.10 or newer |
| Operating system | Linux, macOS or Windows |
| Hardware | Any computer. No GPU is needed: the GPU is modelled in software. |
| Disk | About 5 MB for the code, 10 MB for the saved results |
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
python -m unittest discover -s tests       # about 100 seconds; every test should pass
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

## Planned: real-system integration

Connecting the manager to an inference engine (vLLM) and measuring accuracy on a real model
needs a CUDA GPU and model weights. That is the next phase and is not part of this installation.
