**Environment:** CPython 3.13.11, arm64, Darwin. Corpus 40 samples × 5 iterations. Model warmed before timing; CPU only, `intra_op_threads=1`.

| Path | p50 ms | p95 ms | p99 ms | mean ms | n |
|---|---:|---:|---:|---:|---:|
| Tier 1 (rules) | 0.029 | 0.035 | 0.037 | 0.029 | 200 |
| PII scan + redact | 0.016 | 0.018 | 0.020 | 0.015 | 200 |
| Tier 2 (classifier, uncached) | 31.123 | 37.894 | 45.866 | 31.613 | 200 |
| Tier 2 (classifier, cache hit) | 0.001 | 0.001 | 0.001 | 0.001 | 200 |
| Cascade: short-circuit (obvious attack) | 0.036 | 0.056 | 0.405 | 0.056 | 20 |
| Cascade: full path (clean text, uncached) | 38.181 | 44.724 | 47.424 | 39.349 | 20 |
| Cascade: rules + PII only (Tier 2 disabled) | 0.045 | 0.060 | 0.068 | 0.046 | 200 |

- *Tier 2 (classifier, uncached):* Result cache disabled (`cache_size=0`); every call runs inference.
- *Tier 2 (classifier, cache hit):* Same input repeated. Real traffic repeats system prompts and retries, so this path is common in practice.
- *Cascade: short-circuit (obvious attack):* Tier 1 blocks confidently; Tiers 2-3 never run. Unaffected by the classifier cache because the classifier is never reached.
- *Cascade: full path (clean text, uncached):* Every enabled tier runs, plus PII. Unique input each call.
- *Cascade: rules + PII only (Tier 2 disabled):* Configuration for latency-critical deployments.

**Short-circuit saving:** an unambiguous attack is decided in 0.04 ms versus 38.18 ms for the full path — **1059× faster**. This is the entire argument for ordering the tiers by cost.

