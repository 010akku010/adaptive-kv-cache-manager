"""
Real-hardware side of the project (needs PyTorch; the simulator does not).

* ``kv_quant``      -- int8 KV-block quantization (the real COMPRESS action)
* ``tensor_store``  -- real tensors behind the shared placement manager, so every
                       policy (ours and the baselines) moves real memory unchanged
* ``engine``        -- a multi-turn serving loop on a Hugging Face model with a
                       tiered, policy-managed KV cache; measures real TTFT
* ``calibrate``     -- measures the hardware numbers the simulator assumes
* ``quality``       -- measures the accuracy cost of compressed KV blocks

Install with ``pip install -e ".[gpu]"``. Everything also runs on CPU (slowly) so
it can be tested without a GPU; numbers measured on CPU are not GPU numbers.
"""
