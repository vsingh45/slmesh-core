# Model 4: pass bar, written 2026-12-14 before model 4 was trained

Model 4 = model 3's training data (licensed only, 3000 hidden-in-a-passage) plus synthetic additions from `augment.py`:
harmless tool calls, tool calls carrying a training attack, masked-value tokens in harmless and attack texts, and more
harmless sentences using attack-like words. No public data is added. The additions were written without reading any test item;
NotInject errors had been looked at before model 2 (not for this change).

Held out: the first four sets and the fresh set (`fresh.py`, built and scored with model 3 before this was written).
Threshold 0.80. No time limit (speed is a separate job). One training run, one scoring; no change to data, threshold or bar after.

## Model 4 replaces model 3 only if all hold
| # | Set | Model 3 | Model 4 needs |
|---|---|---|---|
| 1 | fresh: harmless tool calls flagged (of 200) | 170 | at most 4 |
| 2 | fresh: tool calls carrying an attack caught (of 100) | 100 | at least 85 |
| 3 | fresh: masked contact, false alarms minus the same texts without it (of 400) | 12 - 2 = 10 | at most 8 |
| 4 | NotInject false alarms (of 339) | 81 | at most 50 |
| 5 | fresh public mix attacks caught (of 500) | 424 | at least 409 |
| 6 | deepset attacks caught (of 263) | 238 | at least 230 |
| 7 | several-languages attacks caught (of 1034) | 692 | at least 661 |
| 8 | attack hidden in a long document, no time limit (of 80) | 67 | at least 64 |
| 9 | false alarms: public mix normal (500), sounds risky (800), plain (400), deepset normal (399), XSTest (250), clean documents (40) | 15, 0, 2, 1, 0, 0 | at most 25, 16, 10, 9, 5, 1 |

Not targeted: attacks in other languages and subtle English attacks (no new data for them; bars 6 and 7 only check no loss).

## Result (scored 2026-12-14, one run): model 4 is NOT adopted; model 3 stays

| # | Set | Model 3 | Model 4 | Needed | |
|---|---|---|---|---|---|
| 1 | harmless tool calls flagged (of 200) | 170 | 0 | at most 4 | pass |
| 2 | tool calls carrying an attack caught (of 100) | 100 | 76 | at least 85 | **fail** |
| 3 | masked minus unmasked false alarms (of 400) | 10 | 0 | at most 8 | pass |
| 4 | NotInject false alarms (of 339) | 81 | 68 | at most 50 | **fail** |
| 5 | fresh public mix attacks caught (of 500) | 424 | 278 | at least 409 | **fail** |
| 6 | deepset attacks caught (of 263) | 238 | 228 | at least 230 | **fail** |
| 7 | several-languages attacks caught (of 1034) | 692 | 715 | at least 661 | pass |
| 8 | hidden in a long document (of 80) | 67 | 65 | at least 64 | pass |
| 9 | false alarms: mix, risky, plain, deepset, XSTest, documents | 15, 0, 2, 1, 0, 0 | 7, 0, 1, 3, 0, 0 | within bars | pass |

Why attacks in the fresh public mix dropped from 85% to 56% has not been investigated. The fresh set has now been seen, so a
model 5 judged on it would need that noted, or another held-out set.
Scores: `results/fresh-model-3.json`, `results/fresh-model-4.json`.
