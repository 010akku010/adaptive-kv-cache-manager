#!/usr/bin/env bash
# Phase II GPU runs, in order. Paste into a Kaggle / Colab notebook cell prefixed with `!bash`, or run
# in a terminal on any CUDA machine from the repository root. See docs/GPU_GUIDE.md for what each step
# produces and how long to expect.
#
#   bash scripts/gpu_phase2.sh [MODEL]          # default: Qwen/Qwen2.5-0.5B-Instruct
set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-0.5B-Instruct}"
TAG="$(echo "$MODEL" | tr '/' '_')"
mkdir -p results/gpu

python - <<'EOF'
import torch
assert torch.cuda.is_available(), "no CUDA device: switch the notebook accelerator to GPU"
print("GPU:", torch.cuda.get_device_name(), "| torch", torch.__version__)
EOF

echo "== 0. install + sanity tests"
python -m pip install -q -e ".[gpu]"
python -m unittest tests.test_gpu

echo "== 1. calibrate the hardware numbers the simulator assumes"
python -m src.gpu.calibrate --model "$MODEL" --out "results/gpu/profile_${TAG}.json"

echo "== 2. re-run the simulator with the measured numbers (synthetic + real traces)"
for regime in default host-starved; do
  python -m src.experiment --workloads zipf,bursty,uniform,long_context,real --regime "$regime" --set full \
    --seeds 5 --jobs "$(nproc)" --profile-file "results/gpu/profile_${TAG}.json" \
    --out "results/gpu/sim_calibrated_${regime}.json" > "results/gpu/sim_calibrated_${regime}.txt"
done
python -m src.analysis results/gpu/sim_calibrated_*.json > results/gpu/sim_calibrated_analysis.txt

echo "== 3. accuracy cost of int8-compressed KV blocks (WikiText-2 test split)"
python -m pip install -q datasets
python - <<'EOF'
from datasets import load_dataset
text = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
open("results/gpu/wikitext2_test.txt", "w", encoding="utf-8").write(text)
EOF
for which in oldest random; do
  python -m src.gpu.quality --model "$MODEL" --text-file results/gpu/wikitext2_test.txt --which "$which" \
    --out "results/gpu/quality_${TAG}_${which}.json"
done

echo "== 4. real-engine replay of the same traces (measured TTFT), host-starved pools"
python -m src.gpu.engine --model "$MODEL" --workload real --duration 200 --seeds 3 \
  --policies "LRU+offload,MTDS-style,Ladder 0.25,Ours-ms,Ours-ms+tuner b=0.2,Ours-ms+host+tuner b=0.2" \
  --profile-file "results/gpu/profile_${TAG}.json" --out "results/gpu/engine_real_${TAG}.json"

echo "== done: download results/gpu/ (Kaggle: Output tab; Colab: Files panel) and commit it"
