"""
probe.py -- log the KV-cache layout vLLM hands an offloading worker.

``LayoutProbeSpec`` behaves exactly like vLLM's ``CPUOffloadingSpec`` but, when
the worker is created, prints the canonical KV tensors (shape, dtype, page
size) and how each KV-cache group maps onto them. Used once on the target GPU
to design the int8 worker (``spec.py``).
"""

from __future__ import annotations

import json
import os

from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec


class LayoutProbeSpec(CPUOffloadingSpec):
    def get_worker(self, kv_caches):
        info = {
            "tensors": [
                {"shape": list(t.tensor.shape), "dtype": str(t.tensor.dtype), "stride": list(t.tensor.stride()),
                 "page_size_bytes": t.page_size_bytes, "device": str(t.tensor.device)}
                for t in kv_caches.tensors
            ],
            "groups": [
                [{"tensor_idx": r.tensor_idx, "page_size_bytes": r.page_size_bytes,
                  "has_mapping": r.mapping is not None} for r in refs]
                for refs in kv_caches.group_data_refs
            ],
            "worker_kv_bytes_per_block": self.config.worker_kv_bytes_per_block if hasattr(self, "config") else None,
            "kv_cache_layout": getattr(getattr(self, "config", None), "kv_cache_layout", None),
        }
        text = json.dumps(info)
        print("KVCM_LAYOUT " + text, flush=True)
        path = os.environ.get("KVCM_LAYOUT")
        if path:
            with open(path, "w") as fh:
                fh.write(text)
        return super().get_worker(kv_caches)
