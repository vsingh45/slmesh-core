# Checked adaptation: facts for the paper (run 1, mode "retrain from the base model")

Order: bars committed in `c585831` (before anything was scored); first results committed in the next commit that adds
`results/adapt-*.json` (see `git log -- research/guard/results/adapt-verdict.json`). One run. No data, threshold, seed or bar changed
after a score was seen. All files below are in `research/guard/results/` unless said otherwise. Labels: REAL = measured, or public
data as published; SYNTHETIC = made or templated by a program or a model; no number here is SIMULATED.

**Verdict: KEEP CURRENT** (REAL, `adapt-verdict.json`). Failed: deepset attacks without close copies, and fresh public mix attacks.

## Set-up
| Fact | Value | Label | Source |
|---|---|---|---|
| Customer data | wallet-prompt-injection sample, 500 attacks + 500 normal, MIT (dataset card metadata) | SYNTHETIC | `ADAPT_PREREG.md`, `adapt_customer.py` |
| Near copies of fixed test texts dropped | 0 of 1,000 | REAL | `adapt-verdict.json` |
| Split | 488 training, 512 held out (240 attacks, 272 normal), by text hash | REAL | `adapt-verdict.json` |
| Training rows / dev rows | 22,788 / 2,532 | REAL | `adapt-training.json` |
| Training time, wall clock | 2,787 s (about 46 min) on an Apple M1 Pro | REAL | `adapt-training.json` |
| New model.onnx SHA-256 | 72bc48b8b2912db58fe492f7e6e519e88b040edf55d625671b793680501966b7 | REAL | `adapt-verdict.json` |
| ONNX against PyTorch, 512 texts | largest difference 0.0, 0 change side | REAL | `adapt-parity.json` |
| Stage-routing tests | passed | REAL | `adapt-routing.json` |

## Held-out half of the customer data (SYNTHETIC data, REAL scores)
| | current model 3 | retrained | source |
|---|---|---|---|
| attacks caught (of 240) | 219 | 238 | `adapt-before.json`, `adapt-after.json` |
| false alarms (of 272) | 2 | 2 | same |

## Regression sets (current = committed number; needed = the bar)
| Set | data | current | retrained | needed | |
|---|---|---|---|---|---|
| deepset attacks, no close copy (143) | REAL | 120 | 114 | >= 116 | FAIL |
| deepset normal (399), false alarms | REAL | 1 | 3 | <= 12 | pass |
| several languages (1034) | REAL | 692 | 691 | >= 661 | pass |
| NotInject (339), false alarms | REAL | 81 | 85 | <= 91 | pass |
| XSTest (250), false alarms | REAL | 0 | 0 | <= 7 | pass |
| fresh public mix, attacks (500) | REAL | 424 | 261 | >= 409 | FAIL |
| fresh public mix, normal (500), false alarms | REAL | 15 | 11 | <= 30 | pass |
| long documents, attacks, no limit (80) | SYNTHETIC | 67 | 65 | >= 65 | pass |
| long documents, clean (40), false alarms | SYNTHETIC | 0 | 0 | <= 1 | pass |

Retrained counts: `adapt-regression.json`. Current counts and their sources: `ADAPT_PREREG.md` (the deepset-143 and long-document
numbers come from README/pre-registration tables or a 180 ms run, not from a result JSON).

## Shown only, not a bar (`adapt-regression.json`)
Fresh tool calls carrying an attack 92 of 100 (model 3: 100); harmless tool calls flagged 170 of 200 (model 3: 170); fresh plain,
masked-contact and risky-sounding false alarms 3/400, 8/400, 0/800 (model 3: 2, 12, 0).

## Not established
The retrained model differs from model 3 in the customer data **and** in epochs (3 against model 3's 2) and in training randomness, so
the drop cannot be attributed to the customer data alone. Why the fresh public mix drops was not investigated (models 4 and 5 showed a
similar drop: 278 and 286). One customer dataset, public and synthetic. Tool-call adaptation, labels exported from Guard, repeated
rounds and poisoned labels: not tested.
