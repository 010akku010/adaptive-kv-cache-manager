"""
calibrate.py

Measures, on the machine it runs on, every speed the simulator assumes in
``hardware.py``, and writes them as a profile that both the simulator
(``python -m src.experiment --profile-file ...``) and the GPU engine load.

What is measured and how
------------------------
* **PCIe** -- host->GPU copies of pinned buffers of 1, 4, 16 and 64 KV blocks;
  a least-squares line ``t = setup + size / bandwidth`` gives
  ``pcie_setup_ms`` (intercept) and ``pcie_gb_per_s`` (1 / slope). GPU->host
  is measured the same way and reported (the simulator uses one figure).
* **Recompute rate** -- time to recompute *one 16-token block* on top of a
  512-token prefix, and the throughput of a long prefill (medians of
  repeats). A forward pass costs a fixed setup plus a per-token amount, so
  ``prefill_tokens_per_s`` is the long-prefill throughput and
  ``forward_setup_ms`` is what the one-block pass took beyond its tokens'
  share (on small models it dominates: ~28 of ~30 ms on a T4). The simulator
  charges the setup once per pass, as the real engine pays it.
* **Decode** -- one-token forward on a 512-token cache.
* **Compression** -- the real int8 quantizer (``kv_quant``): measured memory
  saving and dequantize time per MB.

Usage (on the GPU)::

    python -m src.gpu.calibrate --model Qwen/Qwen2.5-0.5B-Instruct --out results/profile_t4.json
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from src.gpu.kv_quant import compression_savings, dequantize_block, quantize_block
from src.hardware import ServingProfile, save_profile


def _timer(device: torch.device) -> Callable[[Callable[[], Any], int], float]:
    def median_ms(fn: Callable[[], Any], repeats: int) -> float:
        fn()  # warm-up
        samples = []
        for _ in range(repeats):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples.append((time.perf_counter() - start) * 1000.0)
        return statistics.median(samples)

    return median_ms


def fit_line(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    """Least-squares ``y = intercept + slope * x``; returns (intercept, slope)."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - slope * mx, slope


def measure_transfers(device: torch.device, block_bytes: int, repeats: int = 20) -> Dict[str, Any]:
    median_ms = _timer(device)
    sizes_mb: List[float] = []
    h2d: List[float] = []
    d2h: List[float] = []
    for n_blocks in (1, 4, 16, 64):
        n = block_bytes * n_blocks
        host = torch.empty(n, dtype=torch.uint8, pin_memory=device.type == "cuda")
        dev = torch.empty(n, dtype=torch.uint8, device=device)
        sizes_mb.append(n / 1e6)
        h2d.append(median_ms(lambda: dev.copy_(host, non_blocking=True), repeats))
        d2h.append(median_ms(lambda: host.copy_(dev, non_blocking=True), repeats))
    h_setup, h_slope = fit_line(sizes_mb, h2d)
    d_setup, d_slope = fit_line(sizes_mb, d2h)
    return {
        "sizes_mb": [round(s, 4) for s in sizes_mb],
        "h2d_ms": [round(t, 4) for t in h2d],
        "d2h_ms": [round(t, 4) for t in d2h],
        "h2d_setup_ms": max(0.0, h_setup),
        "h2d_gb_per_s": 1.0 / h_slope if h_slope > 0 else float("inf"),
        "d2h_setup_ms": max(0.0, d_setup),
        "d2h_gb_per_s": 1.0 / d_slope if d_slope > 0 else float("inf"),
    }


def measure_compression(block: torch.Tensor, repeats: int = 50) -> Dict[str, float]:
    median_ms = _timer(block.device)
    q = quantize_block(block)
    mb = block.numel() * block.element_size() / 1e6
    return {
        "compression_savings": compression_savings(block),
        "quantize_ms_per_mb": median_ms(lambda: quantize_block(block), repeats) / mb,
        "dequantize_ms_per_mb": median_ms(lambda: dequantize_block(q), repeats) / mb,
    }


@torch.no_grad()
def measure_model(model: Any, block_tokens: int = 16, prefix_tokens: int = 512, repeats: int = 10) -> Dict[str, float]:
    from transformers import DynamicCache

    device = next(model.parameters()).device
    median_ms = _timer(device)
    vocab = model.config.vocab_size
    prefix = torch.randint(0, vocab, (1, prefix_tokens), device=device)
    base = model(input_ids=prefix, use_cache=True).past_key_values

    def on_prefix(n_tokens: int) -> Callable[[], Any]:
        ids = torch.randint(0, vocab, (1, n_tokens), device=device)

        def run() -> Any:
            cache = DynamicCache(config=model.config)
            for i, layer in enumerate(base.layers):
                cache.update(layer.keys, layer.values, i)
            return model(input_ids=ids, past_key_values=cache, use_cache=True)

        return run

    block_ms = median_ms(on_prefix(block_tokens), repeats)
    decode_ms = median_ms(on_prefix(1), repeats)
    long_ms = median_ms(lambda: model(input_ids=prefix, use_cache=True), repeats)
    return {
        "block_recompute_ms": block_ms,
        "decode_ms_per_token": decode_ms,
        "long_prefill_tokens_per_s": prefix_tokens / long_ms * 1000.0,
        "block_recompute_tokens_per_s": block_tokens / block_ms * 1000.0,
    }


def fit_forward_setup(speeds: Dict[str, float], block_tokens: int) -> float:
    """Fixed cost of a forward pass: the one-block pass beyond its tokens' share at long-prefill speed."""
    marginal = block_tokens / speeds["long_prefill_tokens_per_s"] * 1000.0
    return max(0.0, speeds["block_recompute_ms"] - marginal)


def calibrate(model: Any, block_tokens: int = 16, name: Optional[str] = None) -> Tuple[ServingProfile, Dict[str, Any]]:
    from src.gpu.engine import model_profile_from_config

    param = next(model.parameters())
    device, dtype = param.device, param.dtype
    mp = model_profile_from_config(model.config, dtype)
    block = torch.randn(mp.num_layers, 2, mp.num_kv_heads, block_tokens, mp.head_dim, dtype=dtype, device=device)
    block_bytes = block.numel() * block.element_size()

    transfers = measure_transfers(device, block_bytes)
    comp = measure_compression(block)
    speeds = measure_model(model, block_tokens)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    profile = ServingProfile(
        name=name or f"calibrated-{device_name}-{mp.name}".replace(" ", "_"),
        model=mp,
        pcie_gb_per_s=transfers["h2d_gb_per_s"],
        prefill_tokens_per_s=speeds["long_prefill_tokens_per_s"],
        forward_setup_ms=fit_forward_setup(speeds, block_tokens),
        decode_ms_per_token=speeds["decode_ms_per_token"],
        pcie_setup_ms=transfers["h2d_setup_ms"],
        decompress_ms_per_mb=comp["dequantize_ms_per_mb"],
        compression_savings=comp["compression_savings"],
    )
    measurements = {
        "device": device_name,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "block_mb": block_bytes / 1e6,
        "transfers": transfers,
        "compression": comp,
        "model": speeds,
    }
    return profile, measurements


def main(argv: Optional[Sequence[str]] = None) -> None:
    from src.gpu.engine import load_model

    p = argparse.ArgumentParser(description="Measure the hardware numbers the simulator assumes.")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--out", default="results/profile_calibrated.json")
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        print("WARNING: no CUDA device; these are CPU numbers, not GPU numbers.")
    model = load_model(args.model, args.dtype)
    profile, measurements = calibrate(model)
    save_profile(profile, args.out, measurements)
    print(f"block size                 {measurements['block_mb']:.3f} MB")
    print(f"PCIe host->GPU             {profile.pcie_gb_per_s:.2f} GB/s + {profile.pcie_setup_ms:.3f} ms setup")
    print(f"PCIe GPU->host             {measurements['transfers']['d2h_gb_per_s']:.2f} GB/s")
    print(f"recompute one block        {measurements['model']['block_recompute_ms']:.2f} ms "
          f"(= {profile.forward_setup_ms:.2f} ms per forward pass + tokens)")
    print(f"prefill                    {profile.prefill_tokens_per_s:.0f} tokens/s after the setup")
    print(f"decode                     {profile.decode_ms_per_token:.2f} ms/token")
    print(f"int8 saving / dequantize   {profile.compression_savings:.3f} / {profile.decompress_ms_per_mb:.3f} ms per MB")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
