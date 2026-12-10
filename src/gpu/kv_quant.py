"""
kv_quant.py

int8 quantization of one KV-cache block: the real implementation of the
COMPRESS action that the simulator only books.

Block layout (shared by the whole ``src.gpu`` package)::

    [num_layers, 2 (K, V), num_kv_heads, block_tokens, head_dim]   fp16 / bf16

Scheme (symmetric, absmax): following KIVI (Liu et al., ICML 2024), keys are
quantized **per channel** (one scale per head-dim channel, shared across the
block's tokens), because a few key channels carry large outliers; values are
quantized **per token** (one scale per token, shared across its channels).

Memory: int8 data is half of fp16; the fp16 scales add ``1/block_tokens +
1/head_dim`` of the int8 data size, so a 16-token block with head_dim 64
shrinks to 0.5 x (1 + 1/16 + 1/64) = 0.539 of its fp16 size: a saving of
0.461, not the 0.5 the simulator assumes (``calibrate`` reports the measured
value and the GPU engine uses it).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

QMAX = 127.0


@dataclass
class QuantizedKV:
    """An int8 KV block plus the fp16 scales needed to reconstruct it."""

    k_q: torch.Tensor  # int8  [L, H, T, D]
    k_scale: torch.Tensor  # fp16 [L, H, 1, D]  per channel
    v_q: torch.Tensor  # int8  [L, H, T, D]
    v_scale: torch.Tensor  # fp16 [L, H, T, 1]  per token
    dtype: torch.dtype  # original dtype

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.k_q, self.k_scale, self.v_q, self.v_scale))

    @property
    def device(self) -> torch.device:
        return self.k_q.device

    def to(self, device: torch.device | str, non_blocking: bool = False, pin: bool = False) -> "QuantizedKV":
        def move(t: torch.Tensor) -> torch.Tensor:
            out = t.to(device, non_blocking=non_blocking)
            return out.pin_memory() if pin and out.device.type == "cpu" else out

        return QuantizedKV(move(self.k_q), move(self.k_scale), move(self.v_q), move(self.v_scale), self.dtype)


def _absmax_quant(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    xf = x.float()
    scale = xf.abs().amax(dim=dim, keepdim=True).clamp_min(1e-8) / QMAX
    q = torch.round(xf / scale).clamp_(-QMAX, QMAX).to(torch.int8)
    return q, scale.to(torch.float16)


def quantize_block(block: torch.Tensor) -> QuantizedKV:
    """Quantize a ``[L, 2, H, T, D]`` block to int8 (keys per channel, values per token)."""
    if block.dim() != 5 or block.shape[1] != 2:
        raise ValueError(f"expected a [layers, 2, kv_heads, tokens, head_dim] block, got {tuple(block.shape)}")
    k_q, k_scale = _absmax_quant(block[:, 0], dim=2)  # reduce over tokens   -> per channel
    v_q, v_scale = _absmax_quant(block[:, 1], dim=3)  # reduce over channels -> per token
    return QuantizedKV(k_q, k_scale, v_q, v_scale, block.dtype)


def dequantize_block(q: QuantizedKV) -> torch.Tensor:
    """Reconstruct the ``[L, 2, H, T, D]`` block in its original dtype."""
    k = q.k_q.float() * q.k_scale.float()
    v = q.v_q.float() * q.v_scale.float()
    return torch.stack((k, v), dim=1).to(q.dtype)


def compression_savings(block: torch.Tensor) -> float:
    """Fraction of the block's memory removed by ``quantize_block`` (measured, not assumed)."""
    full = block.numel() * block.element_size()
    return 1.0 - quantize_block(block).nbytes / full
