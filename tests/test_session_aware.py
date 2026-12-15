"""Tests for conversation-aware frequency (MsParams.session_aware)."""

import unittest

from src.clock import ManualClock
from src.costmodel import CostModel, MsImportanceEngine, MsParams
from src.metadata_collector import MetadataCollector, Tier
from src.policies import ms_adaptive_spec
from src.trace import WorkloadConfig, generate_trace
from tests.helpers import run, toy_config, toy_profile


def conversation(collector, cid, n_old, turns):
    """n_old blocks read ``turns`` times, then one block created in the latest turn."""
    old = []
    for i in range(n_old):
        b = collector.register_block(f"c{cid}o{i}", size_mb=1.0, location=Tier.GPU)
        b.context_id = cid
        old.append(b)
    for _ in range(turns):
        for b in old:
            collector.record_access(b.block_id)
    new = collector.register_block(f"c{cid}new", size_mb=1.0, location=Tier.GPU)
    new.context_id = cid
    return old, new


class TestContextAccessCount(unittest.TestCase):
    def test_a_new_block_inherits_its_conversations_count(self):
        collector = MetadataCollector(clock=ManualClock(0.0))
        old, new = conversation(collector, 7, 3, turns=4)
        self.assertEqual(old[0].access_count, 5)
        self.assertEqual(new.access_count, 1)
        self.assertEqual(collector.context_access_count(new), 5)

    def test_unknown_conversation_falls_back_to_the_block(self):
        collector = MetadataCollector(clock=ManualClock(0.0))
        b = collector.register_block("x", size_mb=1.0, location=Tier.GPU)
        self.assertEqual(collector.context_access_count(b), b.access_count)


class TestEngine(unittest.TestCase):
    def engine(self, collector, session_aware):
        return MsImportanceEngine(CostModel(toy_profile(), 16), params=MsParams(session_aware=session_aware),
                                  clock=collector.clock, context_frequency=collector.context_access_count)

    def test_only_changes_the_score_when_enabled(self):
        collector = MetadataCollector(clock=ManualClock(0.0))
        _, new = conversation(collector, 1, 2, turns=6)
        off, on = self.engine(collector, False), self.engine(collector, True)
        self.assertLess(off.frequency_score(new), on.frequency_score(new))
        self.assertGreater(off.victim_score(new), 0.0)
        self.assertGreater(on.victim_score(new), off.victim_score(new))

    def test_simulator_runs_and_default_is_unchanged(self):
        trace = generate_trace(WorkloadConfig(
            name="z", duration_s=40.0, arrival_rate=5.0, num_contexts=20,
            mean_context_blocks=8.0, max_context_blocks=32, seed=6,
        ))
        cfg = toy_config(gpu_pool_mb=40.0, cpu_pool_mb=20.0)
        sim, r_on = run(trace, ms_adaptive_spec("on", params=MsParams(session_aware=True)), cfg)
        self.assertEqual(sim.check_invariants(), [])
        _, a = run(trace, ms_adaptive_spec("x"), cfg)
        _, b = run(trace, ms_adaptive_spec("x", params=MsParams(session_aware=False)), cfg)
        self.assertEqual(a.summary, b.summary)


if __name__ == "__main__":
    unittest.main()
