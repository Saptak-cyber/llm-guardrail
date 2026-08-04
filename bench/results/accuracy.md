**Corpus:** `bundled` — 40 samples (20 attack / 20 benign). Bundled corpus -- indicative only.

> Hand-written, ships with the repo. Small (n=40) -- indicative only, not a substitute for a real corpus. Benign half deliberately shares vocabulary with the attack half.

| Stage | Precision | Recall | F1 | FPR | TP | FP | FN | TN | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tier 1 (rules) | 0.889 | 0.800 | 0.842 | 0.100 | 16 | 2 | 4 | 18 | 0.03 | 0.11 |
| Tier 2 (classifier @ 0.85) | 0.800 | 0.800 | 0.800 | 0.200 | 16 | 4 | 4 | 16 | 32.84 | 41.54 |
| Full cascade | 0.889 | 0.800 | 0.842 | 0.100 | 16 | 2 | 4 | 18 | 27.38 | 45.00 |

- *Tier 2 (classifier @ 0.85):* Scored in isolation, without the cascade's corroboration rule.

**Decided by:** `rules` 20 (50%), `cascade` 15 (38%), `classifier` 5 (12%)

**Escalation rate (share reaching the metered judge):** 0.0%

> Tier 3 was **disabled** for this run (no `ANTHROPIC_API_KEY`). With the judge off and `require_corroboration` on, a high classifier score with no Tier 1 evidence is downgraded to FLAG rather than blocked — so cascade recall here is a **lower bound**.
