# Checked adaptation: facts for the paper (run 1, mode "retrain from the base model")

Order: bars committed in `c585831` (before anything was scored); first results committed in `83a4b02`. One run.
No data, threshold, seed or bar changed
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

# Run 2: continue from model 3's adapter (bars: `ADAPT_CONTINUE_PREREG.md`, commit `990e97b`, before either result was known)

**Verdict: KEEP CURRENT** (REAL, `adapt-continue-verdict.json`). Failed: deepset attacks, no close copy (143); several languages, attacks (1034); fresh public mix, attacks (500); long documents, attacks, no limit (80).

| Fact | Value | Label | Source |
|---|---|---|---|
| Settings | adapter of model 3, 3,000 replay rows, 2 epochs, learning rate 1e-4 | REAL | `ADAPT_CONTINUE_PREREG.md` |
| Training rows / dev rows | 4,896 / 544 | REAL | `adapt-continue-training.json` |
| Training and export, wall clock | 377 s | REAL | `adapt-continue-training.json` |
| New model.onnx SHA-256 | 22c712c48c1461efcfa4e612c99ea0c9ccaa9665f2c6db4d26f0836f22855ef2 | REAL | `adapt-continue-verdict.json` |
| ONNX against PyTorch | largest difference 0.0001, 0 change side | REAL | `adapt-continue-parity.json` |
| Held-out attacks caught (of 240) | 219 -> 236 | SYNTHETIC data | `adapt-continue-before.json`, `-after.json` |
| Held-out false alarms (of 272) | 2 -> 1 | SYNTHETIC data | same |

| Set | model 3 | run 1 (retrain) | run 2 (continue) | needed | run 2 |
|---|---|---|---|---|---|
| deepset attacks, no close copy (143) | 120 | 114 | 108 | >= 116 | FAIL |
| deepset normal text (399) | 1 | 3 | 0 | <= 12 | pass |
| several languages, attacks (1034) | 692 | 691 | 625 | >= 661 | FAIL |
| NotInject (339) | 81 | 85 | 67 | <= 91 | pass |
| XSTest safe prompts (250) | 0 | 0 | 0 | <= 7 | pass |
| fresh public mix, attacks (500) | 424 | 261 | 347 | >= 409 | FAIL |
| fresh public mix, normal (500) | 15 | 11 | 9 | <= 30 | pass |
| long documents, attacks, no limit (80) | 67 | 65 | 64 | >= 65 | FAIL |
| long documents, clean, no limit (40) | 0 | 0 | 0 | <= 1 | pass |

Run 2 trained on far less data than run 1 and still failed. Why was not investigated; one set of settings was tried.
