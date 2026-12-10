# Derived real-trace data

Compact, text-free files read by `src/realtrace.py` (the `real` workload). They hold only numbers
derived from two public datasets. Regenerate them, byte-identical inputs checked by SHA-256, with:

```bash
python scripts/fetch_traces.py
```

| File | Contents | Derived from |
|---|---|---|
| `burstgpt_arrivals.csv.gz` | `time_s, request_tokens, response_tokens` of the 1,404,294 successful requests (61 days) | BurstGPT `BurstGPT_without_fails_1.csv`, release v1.1 |
| `sharegpt_turns.json.gz` | 50,020 conversations as lists of `[prompt_tokens, reply_tokens]` turns (333,211 turns); token counts estimated as characters / 4; split parts (`<id>_0`, `<id>_1`, ...) joined back | ShareGPT `ShareGPT_V3_unfiltered_cleaned_split.json` |

## Sources and licences

- **BurstGPT**: Y. Wang, Y. Chen, Z. Li, X. Kang, Y. Fang, Y. Zhou, Y. Zheng, Z. Tang, X. He, R. Guo,
  X. Wang, Q. Wang, A. C. Zhou, X. Chu. *BurstGPT: A Real-World Workload Dataset to Optimize LLM
  Serving Systems.* Proc. 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '25),
  2025. doi:10.1145/3711896.3737413. <https://github.com/HPMLL/BurstGPT>. Licence: CC-BY-4.0.
- **ShareGPT** (Vicuna release): conversations shared by ChatGPT users via sharegpt.com, as
  collected for Vicuna (Chiang et al., 2023).
  <https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered>. Licence: the dataset
  card states Apache-2.0; the conversations themselves are user-shared ChatGPT output, whose terms
  the card does not settle. Only per-turn token counts are kept here; no conversation text is
  redistributed.
