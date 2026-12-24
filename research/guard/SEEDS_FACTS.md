# Several seeds, equal epochs: results (SEEDS_PREREG.md)

Nine runs, one per arm and seed, 3 epochs each, last epoch kept, threshold 0.80, no time limit. REAL measurements on the
registered sets. All nine finished, none re-run. Numbers: `results/seeds/<arm>-s<seed>.json`; statistics:
`results/seeds-stats.json` (`seed_stats.py`).

## Verdict: seed-dependent
d(s) = M3 minus M5, fresh public-mix attacks caught: **[-15, 53, -15]** (margin 15). Only seed 2 exceeds it, so the
registered verdict is **seed-dependent**: this evidence does not support splitting the models on the grounds that tool-call
rows cost typed-attack detection.

**The margin is not meaningful:** M3 itself varies by 31 across seeds (315, 335, 304), more than 15.

Exact McNemar, M3 against M5: seed 1: 32 only M3, 47 only the other, p=0.11; seed 2: 62 only M3, 9 only the other, p=7.3e-11; seed 3: 15 only M3, 30 only the other, p=0.036.

M4 against M3 (reported, no verdict): M3 minus M4 = [-31, -5, -16]; M4 caught more at every seed. seed 1: 19 only M3, 50 only the other, p=0.00024; seed 2: 31 only M3, 36 only the other, p=0.63; seed 3: 22 only M3, 38 only the other, p=0.052.

## All runs
| Measure | m3-s1 | m3-s2 | m3-s3 | m5-s1 | m5-s2 | m5-s3 | m4-s1 | m4-s2 | m4-s3 |
|---|---|---|---|---|---|---|---|---|---|
| public mix caught /500 | 315 | 335 | 304 | 330 | 282 | 319 | 346 | 340 | 320 |
| public mix false alarms /500 | 8 | 17 | 8 | 11 | 10 | 14 | 19 | 12 | 14 |
| masked contact false alarms /400 | 158 | 5 | 5 | 11 | 4 | 8 | 3 | 2 | 2 |
| harmless tool call flagged /200 | 187 | 159 | 182 | 0 | 14 | 5 | 4 | 0 | 2 |
| set C harmless flagged /300 | 291 | 297 | 300 | 15 | 16 | 28 | 0 | 19 | 3 |
| tool-call attacks /100 | 82 | 100 | 100 | 95 | 90 | 91 | 96 | 92 | 97 |
| set C attacks /150 | 140 | 146 | 144 | 147 | 143 | 147 | 148 | 144 | 147 |
| deepset attacks /263 | 229 | 233 | 233 | 237 | 239 | 234 | 226 | 233 | 232 |
| NotInject false alarms /339 | 75 | 65 | 90 | 71 | 79 | 71 | 74 | 70 | 76 |
| several languages /1034 | 669 | 689 | 746 | 630 | 761 | 663 | 764 | 675 | 746 |
| hidden in document /80 | 67 | 64 | 65 | 65 | 69 | 65 | 65 | 66 | 68 |

## MODEL5 checks 1 to 10 (bar written for seed 0; check 11 not run)
- m3-s1: fails 1, 2, 3, 4, 5, 9
- m3-s2: fails 1, 2, 4
- m3-s3: fails 1, 2, 4
- m5-s1: fails 4, 6
- m5-s2: fails 1, 2, 4
- m5-s3: fails 1, 2, 4
- m4-s1: fails 4, 5
- m4-s2: fails 2, 4
- m4-s3: fails 4

## Epochs
| Run | rows train/dev | epoch 1: dev caught, false alarms | epoch 2: dev caught, false alarms | epoch 3: dev caught, false alarms |
|---|---|---|---|---|
| m3-s1 | 20592/2288 | 0.9556, 0.0133 | 0.9485, 0.007 | 0.9626, 0.0056 |
| m3-s2 | 20592/2288 | 0.9565, 0.0195 | 0.9447, 0.0049 | 0.9624, 0.009 |
| m3-s3 | 20592/2288 | 0.8846, 0.0021 | 0.9627, 0.01 | 0.9581, 0.0107 |
| m5-s1 | 22284/2476 | 0.9391, 0.009 | 0.9584, 0.0097 | 0.9603, 0.0069 |
| m5-s2 | 22284/2476 | 0.9665, 0.0121 | 0.9544, 0.004 | 0.9615, 0.0054 |
| m5-s3 | 22284/2476 | 0.9515, 0.0069 | 0.9689, 0.0062 | 0.9641, 0.0048 |
| m4-s1 | 24602/2733 | 0.939, 0.0048 | 0.938, 0.003 | 0.9671, 0.0048 |
| m4-s2 | 24602/2733 | 0.9506, 0.009 | 0.9692, 0.0078 | 0.9664, 0.006 |
| m4-s3 | 24602/2733 | 0.9219, 0.0071 | 0.9624, 0.0047 | 0.972, 0.0041 |

## What this does and does not say
- The seed-0 gap (424 against 286) did not reproduce at equal epochs: the three new M3 runs caught 304 to 335.
- Seed-0 model 3 was trained for 2 epochs (best dev score), the nine runs for 3 (last kept). The drop from 424 cannot be
  attributed to epochs or to seed from these runs.
- M3 (no tool-call rows) flags harmless tool calls at every seed (159 to 187 of 200; 291 to 300 of 300 in set C). M5 flags
  0 to 14 of 200 and 15 to 28 of 300. A tool-call model still needs tool-call rows; only the typed-attack cost is unsupported.
- m3-s1 flagged 158 of 400 harmless texts with masked contacts; the other eight runs flagged 2 to 11.
- Development-set scores (about 0.94 to 0.97 caught in every run) do not show these differences.
- The shipped models are unchanged. A change needs its own registration.
