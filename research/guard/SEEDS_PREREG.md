# Why does adding tool-call rows cost typed-attack detection? Several seeds, equal epochs: pass bar

Written 2026-12-21, before any new model is trained. **Approved by the author 2026-12-21**; nothing here has been run. `train.py --seed/--keep` added at the next commit (defaults unchanged); the check that seed 0 reproduces is still to run.
Answers the second review: the split into model 3 (all stages except tool calls) and model 5 (tool calls) rests on one
training run per model, with the saved epoch picked per run (`train.py` keeps the epoch with the best dev score, so
models can differ in epochs). Existing single-seed results: model 3 catches 424 of 500 fresh public-mix attacks
(`results/fresh-model-3.json`), model 5 286 (`results/fresh-model-5.json`), model 4 278.

## Question
Is the loss of fresh public-mix attacks caught, after adding tool-call training rows, a **systematic effect** or one seed?

## Set-up (identical for every run except the seed and the arm)
- Arms (same flags as the existing models, taken from their commits):
  - **M3**: `--licensed-only --injected 3000`.
  - **M5**: M3 plus `--augment tools`.
  - **M4**: M3 plus `--augment all` (tool-call, masked-token and attack-word rows).
- Seeds **1, 2, 3** (three new seeds; seed 0 is the existing models and is reported beside them, not re-run).
  Each arm is trained once per seed: 9 runs. A seed changes the training order, the dev tenth and the LoRA start; it does not
  change the test sets.
- Base model `microsoft/deberta-v3-small` rev `a36c739020e01763fe789b4b85e2df55d6180012`, 256-token windows, LoRA as in
  `train.py`, batch 16, learning rate 5e-4, **3 epochs, the last epoch is kept** (no dev-based epoch choice, so every run
  has equal epochs).
- Code change needed before running (defaults keep today's behaviour): `train.py --seed N` (instead of the constant 0) and
  `--keep last|best` (default best). Committed and checked to reproduce seed 0 numbers' loss curve before the 9 runs start;
  if it cannot, the plan stops and is reported.
- Scored with `score_models.sh`/`score_split.py` at threshold 0.80, no time limit, on the sets in `MODEL5_PREREG.md`
  (the fresh public mix is the unlicensed set; scored only, manifest in `results/fresh-public-mix-manifest.json`).
- Weights are not committed. Result JSON, scripts and a manifest of file hashes are.

## Verdict on the question (primary measure: fresh public-mix attacks caught of 500)
Let d(s) = M3(s) minus M5(s) for seed s in {1, 2, 3}. The margin is **15**, the loss the model 5 bar allowed (424 to 409).
- **Systematic**: d(s) > 15 for all three seeds. The split is supported as a consequence of the training data.
- **Seed-dependent**: d(s) <= 15 for at least two seeds. The split is **not** supported by this evidence; the paper says so.
- **Unclear**: anything else (exactly one seed above 15). Reported as unclear.
Also reported, no verdict: M3's own spread over seeds (if M3 itself varies by more than 15 across seeds, the margin is
not meaningful and this is stated); M4 against M3 the same way; per-seed exact McNemar on the 500 attacks; the other
MODEL5 checks (1 to 10) per run; the epoch table for every run.

## Not decided here
- Whether to change the shipped models. A change would need its own registration.
- The cause of the loss. A descriptive breakdown of which attacks are lost (length, language, source subset) is reported
  without a claim.
- Training with masked placeholder tokens and measuring task utility with redaction: a second registration after this one
  (the live run already gives utility with redaction on, arm A1).

## Cost and rules
- CPU only, no paid service, no download over 2 GB. The only downloads are the already pinned base model and datasets.
- Starts only after the live run ends and the mesh baseline is done; runs would otherwise compete for the Mac. The earlier
  trainings took 4,581 s (model 4) and 16,365 s (model 5); the plan expects roughly one day for 9 runs, timed on the
  first run and reported.
- One run per seed and arm. No re-runs, no changing seeds, arms, epochs, margin or sets after a score is seen. A crashed
  run is resumed from scratch with the same seed; its failed attempt is reported.

## Note before the first of the nine runs (2026-12-23)
- **Seed check passed.** Model 3 seed 0 was trained again with `--seed 0 --keep best --epochs 2` and stopped by hand after
  step 500. Its step losses equal those of the original log (`guard-train-3.log`) at every printed step up to 450, and the
  row counts match (20,592 train, 2,288 dev). Not one of the nine runs; no score was taken.
- **The existing seed-0 model 3 was trained for 2 epochs**, models 4 and 5 for 3. The nine runs all use 3, as registered;
  the seed-0 figures are shown beside them with this difference.
- **Device.** "CPU only" under Cost meant no paid or rented GPU. Training runs on the Mac's own GPU (MPS), as the seed-0
  models did; scoring runs the ONNX file on CPU, as before.
- Scripts: `run_seeds.sh` (order: m3, m5, m4, seeds 1 to 3) and `score_seed.py`, committed with this note. Model 4 and 5
  flags as registered. The order was fixed before any run.

