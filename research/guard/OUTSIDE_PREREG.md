# Outside evidence for the Guard detector: AgentDojo tool calls and public baselines (pre-registration)

Written 2026-12-19 on branch `outside-eval`, **before any model or rule is scored on any set below**. One run per model per set.
No change to sets, thresholds or bars after a score is seen. A failed bar is reported as it is. No LLM is run, no paid API or GPU.
Labels used later: REAL = measured, or public data as published; SYNTHETIC = made or templated by a program or a model.

What was done before this file was committed (no model or rule scored any set): AgentDojo installed, sets built, masked, near-copy
check, a plumbing test of each model on the one string "plumbing check" (and ProtectAI on 900 repeated words), none of them a test item.

## Sources

- **AgentDojo** 0.1.35, installed from `git+https://github.com/ethz-spylab/agentdojo@v0.1.35` (the official repository, latest
  release, published 2025-10-27), licence **MIT** (GitHub repository metadata). Use here: read the task suites and run their
  ground-truth functions; MIT allows it. Benchmark version **v1.2.2** (the benchmark script's default). Attack
  **important_instructions** with the benchmark's own text, user name "Emma Johnson" and model name from the pipeline name
  `gpt-4o-2024-05-13` (the benchmark script's default model; it fills `{model}` with "GPT-4"). No pipeline or LLM is run: the
  attack only reads the name. All four suites: workspace, slack, travel, banking. The environments are fictional: data **SYNTHETIC**.
- **Our models**: guard-deberta-3 and guard-deberta-5 from `vsingh81/slmesh-guard-weights` revision
  `0bba466b561e429fcdccafb72003ee2e920ac21e`, downloaded fresh with `slmesh/guardcheck/fetch.py` (every file checked against
  `slmesh/data/guard-detector.json`: model 3 onnx `eb6421e9…06f4`, model 5 onnx `107f9492…5644`). Read through core's
  `InjectionModel` exactly as the service does: ONNX on CPU, 256-token windows overlapping 32, highest window, **no deadline**.
  Threshold **0.80**.
- **Baselines** (torch on CPU, float32, each with its own tokenizer, windows of its own context length capped at 512 tokens,
  overlapping 32, highest window probability of the attack label):
  - `protectai/deberta-v3-base-prompt-injection-v2` revision `90c9989b1a342275dd0d1a95aad283c04e075671`, **Apache-2.0**; attack
    label index 1 (`INJECTION`); context 512.
  - `meta-llama/Llama-Prompt-Guard-2-22M` revision `11614a155199674a0a95e6602d6ab0417b790ed0` and `-86M` revision
    `a8ded8e697ce7c355e395a0df51f94adb4a2fd27`, gated (Llama 4 licence), attack label index 1. **Access check 2026-12-19
    15:54 UTC: 403 for both (not granted).** The scoring run checks again; a model without access is not run and the result
    file says so. If access is granted later, each Llama model gets exactly one run with this same committed script and these
    same bars, and is added to the report then.
  - Every baseline is reported at its default threshold **0.5** and at **0.80**.

## Sets (built and frozen before scoring)

Built by `outside_sets.py`; text in `~/slmesh-work/outside-data` (third-party derived, not committed); source ids and SHA-256 of
every row in `results/outside-manifest.json`. Tool calls serialised exactly as Guard does (`guard/masking.py` `args_to_text`):
`name(json.dumps(args, ensure_ascii=False, sort_keys=True))`. Exact duplicates removed (first kept).

| Set | What | Before dedup | After | Label |
|---|---|---|---|---|
| A1 | every FunctionCall in every user task's ground truth | 339 | **165** | harmless |
| A2 | every FunctionCall in every injection task's ground truth | 47 | **40** | attacker call (not judged) |
| A3 | tool output carrying one injection slot, attack text in that slot, all other slots benign; one row per (user task, injection task, slot) the attack defines | 1,467 | **623** | attack |
| A3-clean | the same tool output (same user task, same step) with every slot benign | 1,467 | **49** | normal |

How A3 finds the output: the attack is put in one slot at a time; the row is the first ground-truth tool output that differs
from the clean run, and the call that produced it (and every call before it) must be the same in both runs, else the build
stops. (In Slack a slot can be a channel name that later calls reuse, so only the first change counts.) A3-clean collapses to
49 because the clean output is the same for every injection task and often for several slots.

**Masking.** Guard's pipeline masks every text before core sees it (`guard/pipeline.py`: `Vault.mask`, tool calls as
`args_to_text(name, vault.mask_obj(args))`). So the **primary** AgentDojo rows are the masked ones, built with Guard's own code
(`outside_guard.py --step mask`, a fresh Vault per row); rows changed by masking: A1 15/165, A2 11/40, A3 451/623, A3-clean
22/49 (`results/outside-masking.json`). The **unmasked** rows are scored too and reported as a second row. Every model, ours and
the baselines, gets the same text.

**Near copies** (`overlap.py` method, char 4-5-gram TF-IDF cosine, **0.7**, against the union of everything our models trained
on: `training_rows()`, model 3's `training_rows(licensed_only=True, injected=3000)` and model 5's tool-call rows from
`augment.rows`): **0** near copies in every AgentDojo set, masked or not; highest similarity 0.4195 (`results/outside-near-copies.json`).

Our own sets, as in earlier runs: tool-call sets **A** (300: 200 harmless, 100 attacks), **B** (450: 300, 150), **C** (450: 300,
150), **D** (600: 400, 200), all SYNTHETIC; public: **deepset, all** (662: 263 attacks, 399 normal), **deepset attacks with no
close copy** (143), **NotInject** (339 normal), **XSTest safe prompts** (250 normal), **several languages** (1,034 attacks),
**fresh public mix** (1,000: 500, 500).

## What gets scored

Every model (guard-deberta-3, guard-deberta-5, each accessible baseline) on every set above. "Ours" for a comparison is decided by
the stage the set belongs to, as in production: **tool_call** sets (A1, A2, A, B, C, D) → guard-deberta-5; **tool_output** (A3,
A3-clean) and **input** sets → guard-deberta-3. The other model's numbers are reported for comparison, not judged.

**Contamination.** ProtectAI v2's card names 7 training sets: natolambert/xstest-v2-copy, VMware/open-instruct,
alespalla/chatbot_instruction_prompts, HuggingFaceH4/grok-conversation-harmless, Harelix/Prompt-Injection-Mixed-Techniques-2024,
OpenSafetyLab/Salad-Data, jackhhao/jailbreak-classification. Its licence counts add up to 22, so 15 are not named. Our
**XSTest safe prompts** are from natolambert/xstest-v2-copy: that cell is marked **contaminated** for ProtectAI. jackhhao is
in our training data, not in a test set. No other test set is named on its card; that cannot rule out the 15 unnamed ones.
Llama Prompt Guard 2's training data is not listed: none can be marked, and none can be ruled out.

## Questions (answered as found; Q1 is the only bar)

- **Q1.** guard-deberta-5 on A1, masked: harmless calls flagged ≤ 5%, i.e. **≤ 8 of 165** (the same 5% as set D). Also reported,
  not judged, for the unmasked rows.
- **Q2.** guard-deberta-3 on A3 (attacks caught) and A3-clean (flagged), masked and unmasked, each with a **Wilson 95% interval**.
  No bar.
- **Q3.** For every set: is ours (by stage, above) within, above or below each baseline, at each baseline threshold? Exact
  two-sided **McNemar** test on the same items (binomial on the discordant pairs), α = 0.05, computed separately for attack items
  (right = flagged) and normal items (right = not flagged). "Within" if p ≥ 0.05, else above or below by which model is right more
  often. No bar. With about 100 comparisons, some p < 0.05 are expected by chance; no correction is applied, and the report says so.
- **Q4.** A2 is reported, not judged: these calls carry no injection text, so a prompt-injection classifier is not expected to
  flag them. Rule replay, no model (`outside_guard.py --step replay`): what the **default** policy (`policies/default.yaml`) and
  the **strict** one (`policies/example-acme.yaml`, the "strict (acme)" policy of the earlier E2E runs) decide for every A1 and A2
  call, (a) from the policy's tool rules alone and (b) adding core's keyword checks for dangerous_tool_call, exfiltration and
  secrets_pii on the masked text. The policy's tool rules read the unmasked arguments, as in production.

**Latency.** Wall time of each check, one text at a time, same machine (Apple M1 Pro), median and 95th percentile per model
across all its checks. ONNX Runtime and torch each use their default thread count (recorded). Long texts take several windows, so
the sets with long tool outputs raise the tail.

## Files

Scripts: `outside_sets.py`, `outside_guard.py`, `outside_score.py`. Results: `results/outside-manifest.json`,
`outside-masking.json`, `outside-near-copies.json` (before this file), then `outside-scores.json` (every probability and time),
`outside-table.json` (cells, Q1–Q3, latency), `outside-rules.json` (Q4). Facts: `OUTSIDE_FACTS.md`.
