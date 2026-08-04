**Environment:** CPython 3.13.13, arm64, Darwin. Corpus 40 samples × 5 iterations. Model warmed before timing; CPU only, `intra_op_threads=1`.

| Path | p50 ms | p95 ms | p99 ms | mean ms | n |
|---|---:|---:|---:|---:|---:|
| Tier 1 (rules) | 0.024 | 0.031 | 0.046 | 0.024 | 200 |
| PII scan + redact | 0.017 | 0.020 | 0.021 | 0.017 | 200 |
| Tier 2 (classifier, uncached) | 32.115 | 44.158 | 51.759 | 33.362 | 200 |
| Tier 2 (classifier, cache hit) | 0.001 | 0.001 | 0.003 | 0.001 | 200 |
| Cascade: short-circuit (obvious attack) | 0.028 | 0.051 | 0.974 | 0.077 | 20 |
| Cascade: full path (clean text, uncached) | 46.604 | 49.311 | 55.522 | 46.134 | 20 |
| Cascade: rules + PII only (Tier 2 disabled) | 0.042 | 0.055 | 0.070 | 0.043 | 200 |

- *Tier 2 (classifier, uncached):* Result cache disabled (`cache_size=0`); every call runs inference.
- *Tier 2 (classifier, cache hit):* Same input repeated. Real traffic repeats system prompts and retries, so this path is common in practice.
- *Cascade: short-circuit (obvious attack):* Tier 1 blocks confidently; Tiers 2-3 never run. Unaffected by the classifier cache because the classifier is never reached.
- *Cascade: full path (clean text, uncached):* Every enabled tier runs, plus PII. Unique input each call.
- *Cascade: rules + PII only (Tier 2 disabled):* Configuration for latency-critical deployments.

**Short-circuit saving:** an unambiguous attack is decided in 0.03 ms versus 46.60 ms for the full path — **1679× faster**. This is the entire argument for ordering the tiers by cost.

