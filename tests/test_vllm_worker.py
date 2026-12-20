"""Stage 2 worker (src/vllm_ext/spec.py) on real CUDA tensors: needs vLLM and a GPU (run on Kaggle)."""

import unittest

try:
    import torch

    HAVE = torch.cuda.is_available()
    if HAVE:
        from vllm.v1.kv_offload.base import (
            CanonicalKVCacheRef,
            CanonicalKVCaches,
            CanonicalKVCacheTensor,
            GPULoadStoreSpec,
        )
        from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

        from src.vllm_ext.spec import Int8Worker, SlotSpec, dequantize_pages, quantize_pages
except ImportError:
    HAVE = False

from src.vllm_ext.tier import PageFormat, Plan

FMT = PageFormat(page_bytes=8192, head_dim=64)
LAYERS, BLOCKS = 3, 40


def caches(dtype):
    tensors = []
    for _ in range(LAYERS):
        data = (torch.randn(BLOCKS, FMT.values, device="cuda") * 3).to(dtype)
        data[:, :7] *= 40  # outliers
        tensors.append(data.view(torch.int8).contiguous())
    kv = CanonicalKVCaches(
        tensors=[CanonicalKVCacheTensor(tensor=t, page_size_bytes=FMT.page_bytes) for t in tensors],
        group_data_refs=[[CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=FMT.page_bytes) for i in range(LAYERS)]],
    )
    return kv, tensors


def ptrs(kv, ids):
    return resolve_device_pointers(GPULoadStoreSpec(ids, group_sizes=[len(ids)], block_indices=[0]), kv)


def spec(slots, int8):
    return SlotSpec(Plan(keys=list(range(len(int8))), slots=slots, int8=int8))


@unittest.skipUnless(HAVE, "needs vLLM and CUDA")
class TestQuantizer(unittest.TestCase):
    def test_round_trip_error_is_bounded_by_half_a_step(self):
        for dtype in (torch.float16, torch.bfloat16):
            x = (torch.randn(5, FMT.values, device="cuda") * 2).to(dtype)
            packed = torch.empty(5, FMT.slot_bytes, dtype=torch.int8, device="cuda")
            quantize_pages(x.view(torch.int8), FMT, dtype, packed)
            y = dequantize_pages(packed, FMT, dtype).view(dtype).float()
            groups = x.float().reshape(5, FMT.groups, FMT.head_dim)
            step = groups.abs().amax(dim=2, keepdim=True) / 127
            err = (y.reshape_as(groups) - groups).abs()
            # half a quantization step, plus the fp16 rounding of the scale and of the output
            self.assertTrue(bool((err <= step * 0.51 + groups.abs() * 1e-2 + 1e-3).all()), dtype)


@unittest.skipUnless(HAVE, "needs vLLM and CUDA")
class TestWorker(unittest.TestCase):
    def run_round_trip(self, dtype):
        kv, tensors = caches(dtype)
        before = [t.clone() for t in tensors]
        w = Int8Worker(kv, FMT, num_slots=64, dtype=dtype)
        src = [3, 7, 9, 11, 12]
        slots = [(0, 1), (5, 2), (9, 8), (20, -1), (21, -1)]
        int8 = [False, False, False, True, True]
        self.assertTrue(w.submit_store(1, ptrs(kv, src), spec(slots, int8)))
        w.wait({1})
        self.assertEqual([r.job_id for r in w.get_finished()], [1])
        dst = [30, 31, 32, 33, 34]
        for t in tensors:
            t[dst] = 0
        self.assertTrue(w.submit_load(2, spec(slots, int8), ptrs(kv, dst), expedited=True))
        w.wait({2})
        self.assertEqual([r.job_id for r in w.get_finished()], [2])
        torch.cuda.synchronize()
        for layer, t in enumerate(tensors):
            # full precision: byte-exact
            self.assertTrue(torch.equal(t[dst[:3]], before[layer][src[:3]]), layer)
            # int8: close to the original values
            got = t[dst[3:]].view(dtype).float()
            want = before[layer][src[3:]].view(dtype).float()
            step = want.reshape(2, FMT.groups, FMT.head_dim).abs().amax(dim=2, keepdim=True) / 127
            err = (got - want).abs().reshape(2, FMT.groups, FMT.head_dim)
            self.assertTrue(bool((err <= step * 0.51 + want.abs().reshape_as(err) * 1e-2 + 1e-3).all()), layer)
            # untouched blocks stay untouched
            others = [b for b in range(BLOCKS) if b not in dst]
            self.assertTrue(torch.equal(t[others], before[layer][others]), layer)
        w.shutdown()

    def test_round_trip_fp16(self):
        self.run_round_trip(torch.float16)

    def test_round_trip_bf16(self):
        self.run_round_trip(torch.bfloat16)

    def test_only_full_or_only_int8(self):
        kv, tensors = caches(torch.float16)
        before = [t.clone() for t in tensors]
        w = Int8Worker(kv, FMT, num_slots=16, dtype=torch.float16)
        w.submit_store(1, ptrs(kv, [0, 1]), spec([(0, 1), (2, 3)], [False, False]))
        w.submit_store(2, ptrs(kv, [2]), spec([(4, -1)], [True]))
        w.wait({1, 2})
        w.submit_load(3, spec([(2, 3)], [False]), ptrs(kv, [39]))
        w.wait({3})
        self.assertEqual(sorted(r.job_id for r in w.get_finished()), [1, 2, 3])
        for layer, t in enumerate(tensors):
            self.assertTrue(torch.equal(t[39], before[layer][1]))

    def test_pointers_for_other_tensors_are_rejected(self):
        kv, _ = caches(torch.float16)
        other, _ = caches(torch.float16)
        w = Int8Worker(kv, FMT, num_slots=8, dtype=torch.float16)
        with self.assertRaises(RuntimeError):
            w.block_ids(ptrs(other, [1]))


if __name__ == "__main__":
    unittest.main()
