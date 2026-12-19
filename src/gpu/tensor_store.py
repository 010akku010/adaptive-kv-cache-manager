"""
tensor_store.py

``TensorPlacementManager``: the shared ``TierPlacementManager`` with real
tensors behind it.

The base class decides what an action *means* (including its documented
fallbacks: MIGRATE with a full host becomes EVICT, pinned blocks are left
alone, compress-once). This subclass lets the base class decide, then applies
exactly the executed action to the block's tensor:

    MIGRATE   -> copy to host memory (pinned when on CUDA), free the GPU copy
    COMPRESS  -> int8-quantize in place (kv_quant), on whichever tier it is
    COMPRESS_MIGRATE -> int8-quantize on the GPU, then copy the smaller block to
                host memory and free the GPU copy (half the bytes cross PCIe)
    EVICT     -> drop the tensor (it must be recomputed if read again)

Because every policy -- ours and the baselines -- already acts only through
the placement manager, all of them run on real memory without changes.

Every copy and (de)quantization is timed, so a run reports what the
operations really cost next to what the simulator assumes.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, List, Optional, Union

import torch

from src.gpu.kv_quant import QuantizedKV, dequantize_block, quantize_block
from src.memory_tracker import MemoryTracker
from src.metadata_collector import MetadataCollector, Tier
from src.placement import PlacementResult, TierPlacementManager

BlockData = Union[torch.Tensor, QuantizedKV]


def nbytes(data: BlockData) -> int:
    if isinstance(data, QuantizedKV):
        return data.nbytes
    return data.numel() * data.element_size()


class TensorPlacementManager(TierPlacementManager):
    """Placement manager that also moves, compresses and frees the real KV tensors."""

    def __init__(
        self,
        collector: MetadataCollector,
        tracker: MemoryTracker,
        device: Union[str, torch.device] = "cuda",
        pin_host_memory: Optional[bool] = None,
    ) -> None:
        super().__init__(collector, tracker)
        self.device = torch.device(device)
        self.pin_host_memory = self.device.type == "cuda" if pin_host_memory is None else pin_host_memory
        self._data: Dict[str, BlockData] = {}
        self.timings_ms: Dict[str, List[float]] = defaultdict(list)  # op -> measured durations
        self.bytes_moved: Dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Timing
    # ------------------------------------------------------------------

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _timed(self, op: str, fn):
        self._sync()
        start = time.perf_counter()
        out = fn()
        self._sync()
        self.timings_ms[op].append((time.perf_counter() - start) * 1000.0)
        return out

    # ------------------------------------------------------------------
    # Block data
    # ------------------------------------------------------------------

    def put(self, block_id: str, tensor: torch.Tensor) -> None:
        """Attach freshly computed KV (already on ``device``) to a registered GPU block."""
        if self.collector.get(block_id).location != Tier.GPU:
            raise ValueError(f"block {block_id} must be on the GPU tier to receive new KV")
        self._data[block_id] = tensor

    def has_data(self, block_id: str) -> bool:
        return block_id in self._data

    def promote(self, block_id: str) -> None:
        """
        Bring a host-resident block back to the GPU (bookkeeping and tensor).

        The caller must have made room first (as the simulator does).
        """
        block = self.collector.get(block_id)
        if block.location != Tier.CPU:
            raise ValueError(f"block {block_id} is not on the host tier")
        self.tracker.move_block(block, Tier.GPU)
        data = self._data[block_id]
        self.bytes_moved["h2d"] += nbytes(data)
        self._data[block_id] = self._timed("h2d", lambda: data.to(self.device, non_blocking=True))

    def read(self, block_id: str) -> Optional[torch.Tensor]:
        """Full-precision KV of a GPU-resident block (dequantized if needed); None if evicted."""
        block = self.collector.get(block_id)
        if block.location == Tier.EVICTED:
            return None
        if block.location != Tier.GPU:
            raise ValueError(f"block {block_id} is on {block.location.value}; promote it first")
        data = self._data[block_id]
        if isinstance(data, QuantizedKV):
            return self._timed("dequantize", lambda: dequantize_block(data))
        return data

    def read_through(self, block_id: str) -> torch.Tensor:
        """
        Copy a host-resident block to the GPU for one use without caching it there
        (the GPU had no room even after forced eviction: the simulator's OOM case).
        """
        block = self.collector.get(block_id)
        if block.location != Tier.CPU:
            raise ValueError(f"block {block_id} is not on the host tier")
        data = self._data[block_id]
        self.bytes_moved["h2d"] += nbytes(data)
        on_gpu = self._timed("h2d", lambda: data.to(self.device, non_blocking=True))
        if isinstance(on_gpu, QuantizedKV):
            return self._timed("dequantize", lambda: dequantize_block(on_gpu))
        return on_gpu

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def apply(self, block_id: str, action: str) -> PlacementResult:
        result = super().apply(block_id, action)
        self._mirror(block_id, result.executed_action)
        return result

    def _mirror(self, block_id: str, executed: str) -> None:
        if executed == "KEEP" or block_id not in self._data:
            return
        data = self._data[block_id]
        if executed == "EVICT":
            del self._data[block_id]
        elif executed == "MIGRATE":
            self.bytes_moved["d2h"] += nbytes(data)
            self._data[block_id] = self._timed(
                "d2h", lambda: self._to_host(data)
            )
        elif executed == "COMPRESS":
            if isinstance(data, torch.Tensor):
                self._data[block_id] = self._timed("quantize", lambda: quantize_block(data))
        elif executed == "COMPRESS_MIGRATE":
            if isinstance(data, torch.Tensor):
                data = self._timed("quantize", lambda: quantize_block(data))
            self.bytes_moved["d2h"] += nbytes(data)
            self._data[block_id] = self._timed("d2h", lambda: self._to_host(data))

    def _to_host(self, data: BlockData) -> BlockData:
        if isinstance(data, QuantizedKV):
            return data.to("cpu", pin=self.pin_host_memory)
        out = data.to("cpu")
        return out.pin_memory() if self.pin_host_memory else out

    # ------------------------------------------------------------------
    # Self-checks
    # ------------------------------------------------------------------

    def check_consistency(self) -> List[str]:
        """Every tensor must live where the bookkeeping says the block lives."""
        problems: List[str] = []
        for block in self.collector.all_blocks():
            data = self._data.get(block.block_id)
            if block.location == Tier.EVICTED:
                if data is not None:
                    problems.append(f"{block.block_id}: evicted but still holds data")
                continue
            if data is None:
                problems.append(f"{block.block_id}: on {block.location.value} but has no data")
                continue
            dev = data.device
            want_gpu = block.location == Tier.GPU
            if (dev.type == self.device.type) != want_gpu and self.device.type != "cpu":
                problems.append(f"{block.block_id}: tensor on {dev} but block on {block.location.value}")
            if isinstance(data, QuantizedKV) != block.compressed:
                problems.append(f"{block.block_id}: compressed flag does not match the data")
        return problems
