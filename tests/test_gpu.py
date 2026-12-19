"""
Tests for the real-hardware package (src/gpu). They need PyTorch and transformers
(``pip install -e ".[gpu]"``) and are skipped without them. They run on CPU with a
tiny randomly initialised Llama built locally, so no download and no GPU are needed.
"""

import importlib.util
import os
import tempfile
import unittest

HAVE_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))

if HAVE_TORCH:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    from src.gpu.calibrate import calibrate, fit_line
    from src.gpu.engine import EngineConfig, TieredKVEngine, model_profile_from_config, replay
    from src.gpu.kv_quant import QuantizedKV, compression_savings, dequantize_block, quantize_block
    from src.gpu.quality import evaluate
    from src.gpu.tensor_store import TensorPlacementManager
    from src.hardware import load_profile, save_profile
    from src.memory_tracker import MemoryTracker
    from src.metadata_collector import MetadataCollector, Tier
    from src.policies import PolicySpec, ms_adaptive_spec
    from src.trace import WorkloadConfig, generate_trace
    from tests.helpers import EVICT_ALL, MIGRATE_ALL, NULL_POLICY, ActOnAll

    COMPRESS_ALL = PolicySpec("compress-all", lambda ctx: ActOnAll(ctx, "COMPRESS"))
    COMPRESS_MIGRATE_ALL = PolicySpec("compress-migrate-all", lambda ctx: ActOnAll(ctx, "COMPRESS_MIGRATE"))

    def tiny_model(seed: int = 0):
        torch.manual_seed(seed)
        cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
        return LlamaForCausalLM(cfg).eval()


@unittest.skipUnless(HAVE_TORCH, "needs torch + transformers")
class TestKVQuant(unittest.TestCase):
    def block(self, layers=2, heads=2, tokens=16, dim=64):
        torch.manual_seed(0)
        return torch.randn(layers, 2, heads, tokens, dim)

    def test_round_trip_is_close(self):
        b = self.block()
        rt = dequantize_block(quantize_block(b))
        self.assertEqual(rt.shape, b.shape)
        self.assertEqual(rt.dtype, b.dtype)
        rel = (rt - b).norm() / b.norm()
        self.assertLess(float(rel), 0.01)

    def test_key_outlier_channel_does_not_wreck_other_channels(self):
        # Per-channel key scales: one huge channel must not flatten the rest to zero.
        b = self.block()
        b[:, 0, :, :, 3] *= 1000.0
        rt = dequantize_block(quantize_block(b))
        others = [c for c in range(64) if c != 3]
        rel = (rt[:, 0][..., others] - b[:, 0][..., others]).norm() / b[:, 0][..., others].norm()
        self.assertLess(float(rel), 0.01)

    def test_memory_saving_matches_the_formula(self):
        # int8 data = 1/2 of fp16; fp16 scales add 1/T + 1/D of the int8 size.
        b = self.block().half()
        expected = 1.0 - 0.5 * (1 + 1 / 16 + 1 / 64)
        self.assertAlmostEqual(compression_savings(b), expected, places=6)

    def test_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            quantize_block(torch.zeros(2, 3, 2, 16, 8))


@unittest.skipUnless(HAVE_TORCH, "needs torch + transformers")
class TestTensorPlacement(unittest.TestCase):
    def setUp(self):
        self.collector = MetadataCollector()
        self.tracker = MemoryTracker(gpu_capacity_mb=10.0, cpu_capacity_mb=1.0)
        self.pm = TensorPlacementManager(self.collector, self.tracker, device="cpu")

    def add(self, bid, size=1.0):
        block = self.collector.register_block(bid, size_mb=size, location=Tier.EVICTED,
                                              compression_benefit_mb=size / 2)
        self.tracker.move_block(block, Tier.GPU)
        self.pm.put(bid, torch.randn(2, 2, 2, 16, 8))
        return block

    def test_migrate_compress_evict_follow_the_bookkeeping(self):
        self.add("a"), self.add("b"), self.add("c")
        self.assertEqual(self.pm.apply("a", "MIGRATE").executed_action, "MIGRATE")
        self.assertEqual(self.pm.apply("b", "COMPRESS").executed_action, "COMPRESS")
        self.assertEqual(self.pm.apply("c", "EVICT").executed_action, "EVICT")
        self.assertIsInstance(self.pm._data["b"], QuantizedKV)
        self.assertFalse(self.pm.has_data("c"))
        self.assertIsNone(self.pm.read("c"))
        self.assertEqual(self.pm.check_consistency(), [])

    def test_fallback_to_evict_drops_the_tensor(self):
        self.add("a"), self.add("b")
        self.pm.apply("a", "MIGRATE")  # fills the 1 MB host tier
        result = self.pm.apply("b", "MIGRATE")
        self.assertEqual((result.executed_action, result.fallback_reason), ("EVICT", "cpu_full"))
        self.assertFalse(self.pm.has_data("b"))
        self.assertEqual(self.pm.check_consistency(), [])

    def test_compress_migrate_quantizes_then_offloads(self):
        self.add("a"), self.add("b")
        original = self.pm._data["a"].clone()
        # The 1 MB host takes two compressed blocks, where plain MIGRATE fits only one.
        for bid in ("a", "b"):
            self.assertEqual(self.pm.apply(bid, "COMPRESS_MIGRATE").executed_action, "COMPRESS_MIGRATE")
            self.assertIsInstance(self.pm._data[bid], QuantizedKV)
        self.assertEqual(self.pm.check_consistency(), [])
        self.assertEqual(len(self.pm.timings_ms["quantize"]), 2)
        self.assertEqual(len(self.pm.timings_ms["d2h"]), 2)
        self.pm.promote("a")
        self.assertLess(float((self.pm.read("a") - original).abs().max()), 0.1)

    def test_promote_restores_the_exact_tensor(self):
        self.add("a")
        original = self.pm._data["a"].clone()
        self.pm.apply("a", "MIGRATE")
        self.pm.promote("a")
        self.assertEqual(self.collector.get("a").location, Tier.GPU)
        self.assertTrue(torch.equal(self.pm.read("a"), original))
        self.assertEqual(len(self.pm.timings_ms["h2d"]), 1)


@unittest.skipUnless(HAVE_TORCH, "needs torch + transformers")
class TestEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()

    def two_turns(self, spec, gpu_pool_mb=64.0, cpu_pool_mb=64.0, chunk=2048):
        engine = TieredKVEngine(self.model, spec, EngineConfig(gpu_pool_mb=gpu_pool_mb, cpu_pool_mb=cpu_pool_mb,
                                                               warmup_s=0.0, prefill_chunk_tokens=chunk))
        g = torch.Generator().manual_seed(1)
        first = torch.randint(0, 128, (75,), generator=g).tolist()
        second = torch.randint(0, 128, (21,), generator=g).tolist()
        engine.serve("c", first, now=0.0, reply_tokens=12)
        result = engine.serve("c", second, now=10.0, reply_tokens=1)
        # Ground truth: the whole conversation through the model, no caching at all.
        full = engine._convs["c"].tokens[:-1]  # up to the last prompt token
        with torch.no_grad():
            expected = int(self.model(input_ids=torch.tensor([full])).logits[0, -1].argmax())
        return engine, result, expected

    def test_kept_blocks_give_the_uncached_answer(self):
        engine, result, expected = self.two_turns(NULL_POLICY)
        self.assertEqual(result.first_token, expected)
        self.assertEqual((result.gpu_hits, result.host_hits, result.recomputed), (5, 0, 0))

    def test_host_round_trip_gives_the_uncached_answer(self):
        engine, result, expected = self.two_turns(MIGRATE_ALL)
        self.assertEqual(result.first_token, expected)
        self.assertEqual(result.host_hits, 5)
        self.assertGreater(engine.summary()["measured_h2d_count"], 0)

    def test_chunked_prefill_gives_the_uncached_answer(self):
        # 7-token chunks: the 75-token first turn, the reply and the recompute all span several passes.
        for spec in (NULL_POLICY, EVICT_ALL):
            engine, result, expected = self.two_turns(spec, chunk=7)
            self.assertEqual(result.first_token, expected)

    def test_exact_recompute_gives_the_uncached_answer(self):
        engine, result, expected = self.two_turns(EVICT_ALL)
        self.assertEqual(result.first_token, expected)
        self.assertEqual(result.recomputed, 5)

    def test_compressed_reads_are_counted_and_state_stays_consistent(self):
        engine, result, _ = self.two_turns(COMPRESS_ALL)
        s = engine.summary()
        self.assertGreater(s["compressed_read_ratio"], 0.0)
        self.assertEqual(s["consistency_problems"], 0)

    def test_compress_migrate_round_trip_is_counted_and_consistent(self):
        engine, result, _ = self.two_turns(COMPRESS_MIGRATE_ALL)
        s = engine.summary()
        self.assertEqual(result.host_hits, 5)
        self.assertGreater(s["compressed_read_ratio"], 0.0)
        self.assertGreater(s["compress_migrations"], 0)
        self.assertEqual(s["consistency_problems"], 0)

    def test_blocks_and_tail(self):
        engine, _, _ = self.two_turns(NULL_POLICY)
        conv = engine._convs["c"]
        # 75 + 12 + 21 + 1 = 109 tokens; the cache holds all but the last reply token -> 6 full blocks.
        self.assertEqual(len(conv.tokens), 109)
        self.assertEqual(len(conv.block_ids), 6)

    def test_replay_of_a_trace_under_memory_pressure(self):
        trace = generate_trace(WorkloadConfig(name="t", duration_s=20.0, arrival_rate=2.0, num_contexts=6,
                                              mean_context_blocks=4.0, mean_output_tokens=8.0, seed=2))
        mp = model_profile_from_config(self.model.config, torch.float32)
        block_mb = mp.block_size_mb(16)
        engine = TieredKVEngine(self.model, ms_adaptive_spec(),
                                EngineConfig(gpu_pool_mb=12 * block_mb, cpu_pool_mb=8 * block_mb, warmup_s=0.0))
        s = replay(engine, trace, seed=2)
        self.assertEqual(s["requests"], len(trace.requests))
        self.assertGreater(s["accesses"], 0)
        self.assertEqual(s["consistency_problems"], 0)
        self.assertLessEqual(engine.tracker.gpu.used_mb, engine.tracker.gpu.capacity_mb + 1e-6)


@unittest.skipUnless(HAVE_TORCH, "needs torch + transformers")
class TestCalibrationAndQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny_model()

    def test_fit_line(self):
        self.assertEqual(tuple(round(x, 9) for x in fit_line([1, 2, 3], [3, 5, 7])), (1.0, 2.0))

    def test_calibration_produces_a_loadable_profile(self):
        profile, measurements = calibrate(self.model)
        self.assertGreater(profile.pcie_gb_per_s, 0)
        self.assertGreater(profile.prefill_tokens_per_s, 0)
        self.assertGreater(profile.compression_savings, 0.4)
        self.assertEqual(profile.model.num_layers, 2)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "p.json")
            save_profile(profile, path, measurements)
            self.assertEqual(load_profile(path), profile)

    def test_quality_baseline_is_exact_and_compression_is_measured(self):
        ids = torch.randint(0, 128, (600,), generator=torch.Generator().manual_seed(3)).tolist()
        points = evaluate(self.model, ids, context_tokens=128, eval_tokens=32, fractions=(0.0, 0.5, 1.0),
                          max_windows=3)
        base = points[0]
        self.assertEqual((base.ppl_change_pct, base.top1_agreement, base.mean_kl), (0.0, 1.0, 0.0))
        self.assertEqual(base.windows, 3)
        self.assertGreater(points[2].mean_kl, 0.0)
        self.assertGreater(points[2].top1_agreement, 0.9)


if __name__ == "__main__":
    unittest.main()
