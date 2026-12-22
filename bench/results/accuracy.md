**Corpus:** `jackhhao/jailbreak-classification` — 1044 samples (527 attack / 517 benign). Primary corpus.

> Not in the Tier-2 model's documented training mix.

| Stage | Precision | Recall | F1 | FPR | TP | FP | FN | TN | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tier 1 (rules) | 1.000 | 0.482 | 0.650 | 0.000 | 254 | 0 | 273 | 517 | 0.34 | 1.97 |
| Tier 2 (classifier @ 0.85) | 0.991 | 0.820 | 0.897 | 0.008 | 432 | 4 | 95 | 513 | 291.13 | 1863.14 |
| Full cascade | 1.000 | 0.482 | 0.650 | 0.000 | 254 | 0 | 273 | 517 | 92.41 | 1390.62 |

- *Tier 2 (classifier @ 0.85):* Scored in isolation, without the cascade's corroboration rule.

**Decided by:** `cascade` 563 (54%), `rules` 390 (37%), `classifier` 88 (8%), `pii` 3 (0%)

**Escalation rate (share reaching the metered judge):** 0.0%

> Tier 3 was **disabled** for this run (no `ANTHROPIC_API_KEY`). With the judge off and `require_corroboration` on, a high classifier score with no Tier 1 evidence is downgraded to FLAG rather than blocked — so cascade recall here is a **lower bound**.
