"""
vllm_ext: the cost-aware decision engine running inside vLLM.

vLLM keeps finished requests' KV blocks in its GPU prefix cache and, with the
``OffloadingConnector``, copies them to a CPU tier. Two out-of-tree hooks let
our engine make the decisions there, with no fork of vLLM:

* ``policy.CostAwarePolicy`` -- a ``CachePolicy`` that chooses which CPU
  blocks to drop, ranked by the millisecond cost model (``costmodel.py``) and
  aware that vLLM reuses only a prefix (``scoring.py``);
* ``spec.AdaptiveOffloadingSpec`` -- an ``OffloadingSpec`` whose manager runs
  the decision engine on every block offered for offloading (keep at full
  precision, compress to int8, or do not store) and whose worker performs the
  chosen transfer on real GPU tensors.

Only ``scoring.py`` is importable without vLLM; it holds all policy logic so
that it can be unit-tested on a machine without a GPU.
"""
