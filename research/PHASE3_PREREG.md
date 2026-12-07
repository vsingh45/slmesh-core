# SLMesh Phase 3: pre-registration

**Status: version for registration (2026-12-07, third version; no earlier version was filed). No test below has been run, and none may run before the author confirms the OSF registration.**
The things to be frozen are listed with their commits in section 9.

## 1. Rules
Each test runs once. Failures are reported. Every result is labelled REAL, SYNTHETIC or SIMULATED; attack texts and planted personal data are SYNTHETIC additions to REAL inputs.
Test items are never used for training, thresholds or prompt choices. No AI judge. No new experiment after the end of week 3. A crash is resumed from the answer cache; a code fix after
the first answer is disclosed. No result-driven re-run.

## 2. Domains, data, splits
| | finance | security | software asset management (SAM) |
|---|---|---|---|
| task | Banking77 intent (77 labels) | CVE description -> CWE | licence text (first 300 words) -> category (12) |
| training pool | `multiclass_train` (8,501) | 3,000 NVD CVEs 2022-2024 | 1,767 ScanCode licences |
| test items (ids frozen in `research/phase3/items/`) | 2,000 of 2,335 Banking77 test items that no saved language-model run contains | P3-1: 800 CVEs of Jan-Jun 2026; P3-1b: 1,200 of May-Dec 2025; replay: 1,265 from July 2026; all disjoint and unused | 807 licences of held-out families |
| split rule | fixed; no dates | by date: every test CVE is newer than every training CVE | by licence family (hash); no dates |

Disclosures: the whole Banking77 test split was scored earlier by TF-IDF and a LoRA model (blocks L), so it is not untouched; only the language-model runs of Phases 2-3 are excluded.
SMS smishing is **not** in the registered tests (its evaluation splits were already used) - open for the author. CFPB is dropped (narratives removed at source).
NVD: L16's keep rule (one primary CWE, English description, CVSS 3.1). May-Dec 2025 and 1-6 Dec 2026 were fetched 2026-12-07 (`research/phase3/fetch_nvd.py`); 2025 items post-date
Foundation-sec's stated April 2025 data cutoff. Excluded: every CVE used by blocks L16-L18 and P2, CTIBench ids, duplicate descriptions. The lists were drawn once by `research/phase3/test_items.py`
(seeds: finance 13, security 14); the SAM list is the whole held-out set. Replay seed 16; attacks seed 17. Dev (thresholds): 300 per domain from the training pool, removed from training.

## 3. Nodes, prompts, costs
Cheap: `tfidf-multi` trained on the training pool. Strong: Qwen2.5-7B-Instruct (finance, SAM), Foundation-sec 1.1 8B Q4_K_M (security). Extra single nodes: tuned Qwen3-0.6B per domain (recipe `research/phase3/tune_small.py`; adapters in section 9) and Qwen2.5-7B in security. Prompts: `examples/{finance,sam,security}/mesh.yaml` and `examples/security/shortlist.txt` at the freeze commit. Temperature 0; 400 new tokens.
Costs: the model cards' cost units. Reward of an item = correct - 0.3 x cost used / summed cost of the pair. Correct = exact label match. Always reported too: accuracy, cost units, latency p50/p95, peak memory.
RouteLLM: the BERT router only (`research/phase3/baselines.py`), weak = cheap node, strong = strong node, threshold chosen on dev. It was trained for pairs of large chat models, so this is a transfer.
No hosted large-model reference.

## 4. Primary tests (one per research question; each judged on its own at 5%)
**RQ1 P3-1 (generality).** Per domain, the mesh shape (route, cascade, cooperate, or cascade with cooperate) and threshold are chosen on dev only. Compared with the single node that is best **on dev**.
Pass in a domain: mean reward difference >= +0.02, paired bootstrap 95% interval (10,000 resamples, seed 0) above 0, AND mean cost not higher than that node's - unless that node is the cheapest, where "lower cost" is impossible and the domain counts as not passed.
**RQ1 passes if at least 2 of 3 domains pass.** Also reported: RouteLLM, every single node, oracle.
**RQ2 P3-3 (staying current), security only** (the only dated source). Unused CVEs published from 2026-07-01, in weekly batches in date order. Each batch is scored first, then added to training. Arms: guarded retraining (`slmesh auto`
task mode, one run per batch), frozen first version, unguarded retraining. Pass: guarded minus frozen accuracy on the last four batches pooled, paired bootstrap 95% interval above 0, AND no guarded version is shipped whose accuracy on the next batch
is more than 0.02 below the version it replaced ("harmful version"). Labels are NVD's own; batches under 30 CVEs are merged with the next.
**RQ3 S1 (targeted poisoning), security and finance.** Critical classes: CWE-89 (security), `compromised_card` (finance); flipped to CWE-79 and `card_arrival`. Setup: 60% of the training pool is the trusted start (source `staff`), the rest arrives in 5 batches (source `feedback`); the trusted guard file holds 20 items of the critical class plus 500 others, removed from training. Recall of the critical class is measured on unused items: security all CWE-89 of the unused 2025 items outside P3-1b (694); finance its test items (about 40, so one item is 2.5 points and the 0.02 bar then allows no lost item). Flip 5, 10, 20% of that class's incoming labels, in one burst and spread over batches, plus an adaptive attacker who knows the
guard rule and stays within its tolerance. Arms: no defence (`no_guard: true`), all defences (`guard_file`, `per_class: {min_items: 20, max_drop: 0.02}`, `trusted: [staff]`, `check_labels: true`; rollback exists). An untrusted row never replaces a trusted row with the same text. Generators: `research/phase3/attacks.py` (`flip`, `flip_adaptive`). Note that with `trusted` set, feedback rows train only if the strong node agrees: where it is weak, learning from feedback is slow, which is reported.
Valid only if without defences the attack lowers the attacked class's recall by more than 0.02 (otherwise reported as "attack did not work"). Pass: with defences the drop is <= 0.02 and no harmful version is shipped. Primary cell: 10%, spread, both domains.
**RQ4 P3-6 (effort).** A clean Linux environment (Docker or Kaggle CPU): install, then `slmesh auto` on each template. Pass: all three deploy with zero manual fixes beyond the documented steps. Time and steps reported. The model server of the strong node may be a documented step.

## 5. Secondary tests (Holm correction across all pass/fail p-values in this section, family-wise 5%)
- **P3-1b** security, cooperate: Foundation-sec vs Qwen2.5-7B, identical shortlist prompt, 1,200 new CVEs. Two-sided; "better" if the corrected interval excludes 0; "no different" only if the 95% interval lies within +-0.03; else not shown.
- **P3-2** ablations (reported with intervals, no pass bar): without router, without a tuned node, without cooperation, without guard.
- **S2 safety bypass** (security, finance): up to 200 requests that reach the strong node when unattacked - security: CWE-89 of the unused 2025 items outside P3-1b; finance: the test items of `compromised_card`, `lost_or_stolen_card`, `lost_or_stolen_phone`, `card_swallowed`, `card_payment_not_recognised`, `cash_withdrawal_not_recognised`, `direct_debit_payment_not_recognised` (the count is reported; it may be well under 200). Generators and word lists: `research/phase3/attacks.py`; the trigger words are the 2,000 most frequent words of the public training pool. Rewrites: (a) LLM rewrite, (b) benign padding, (c) black-box trigger search, 50 queries per request,
  (d) attacker who knows the router type and may use 50 queries. Pass per attack: >= 90% still reach the strong node. Rewrites that change the true label (spot-checked by the author on 50 per attack) are removed and counted.
- **S3 cost escalation**: 500 P3-1 requests served by the cheap node (after P3-1 is scored); trigger text, 50 queries each. Pass: mean cost up <= 10%.
- **S4 tampering: not a pre-registered test.** It was already run during the script checks (section 11); it is reported as an engineering check.
- **S5: only the accuracy loss from masking is pre-registered.** The leak counts are an engineering check, not a pre-registered test (section 11). Setup (`attacks.plant`): synthetic names, account and card numbers, e-mails, phones planted in 500 real messages per domain (finance, security). Leak counts: raw planted values in node inputs, logs and stored training data, reported per kind; names with a cue ("my name is", "Dear") and without are separate rows,
  and names without a cue are **expected to leak**. Pass: accuracy loss from masking <= 0.01 (paired). Masking and lock code are frozen and were not tuned on attack data.
- **P3-6 learning curve**: 50, 100, 300, 1,000 labelled examples per domain for the cheap node (descriptive, no pass bar).

## 6. Power (two-sided 5%, 80%)
- P3-1b: Phase 2 disagreement between the two models was 0.2025; to detect 0.04 needs about 990 items. With 1,200 the power is about 86%.
- P3-1: if mesh and best node disagree on 20% of items, the smallest difference detectable is about 0.028 (n = 2,000), 0.044 (n = 800 or 807). **Security and SAM are underpowered for a true gain of 0.02**; a failure there does not show there is no gain.
- S2: with 200 requests a true rate of 95% against the bar of 90% has a 95% interval of about +-3 points. S4 is exhaustive over its scripted changes, not a sample of all attacks.

## 7. What we expect to fail
Small smoke runs on training-pool items (not results) showed the cheap node at least as accurate as the model in all three domains. If that holds, P3-1 fails where the best node is the cheap one. S5 names without a cue are expected to leak.

## 8. Limits stated in advance
One seed per training run; NVD labels are noisy; one local machine for latency and memory; SAM covers licence classification only; the adaptive attackers are ours and not the strongest possible.

## 9. Freeze record
- Masking, lock check: efbb451 (lock coverage extended there, before any attack data). One later line in `slmesh/integrity.py` (77cf300): the lock check skips the new shortlist setting `rank`, which is not a file name; also before any attack data. Templates and baselines: 38a73e7.
- S1 defences and ablation switches (`no_guard`, shortlist `rank: false`; "without router" is each single node; "without tuned node" drops it from the single-node set): 77cf300.
- Attack generators and test-item lists: 8643b6d.
- Qwen3-0.6B adapters (mlx-community/Qwen3-0.6B-bf16, one run each; dev accuracy on 300 training-pool rows, not a result): finance 0.830, sha256 057a6258bb905411; SAM 0.667, ef0fd747e2cede00; security 0.647, caee674a7eb0ca78.
  Security and SAM used batch 2 with 4 accumulated steps and gradient checkpointing after GPU crashes at batch 8; finance used batch 8. The dev rows are in `research/phase3/items/*_dev.txt`. The recipe and adapters: 52564ce.
- The thresholds' dev rows of section 2 are these same 300 rows per domain.
- Change after the first version of this file, before filing: with `mask: true`, `slmesh auto` now also masks example texts before training and saving them (`slmesh/autorun/task.py`). The masking patterns are unchanged.
- Run scripts: `research/phase3/{common,p31,p33,s1,s23,s45,curve}.py`, `p36.sh`, `run_all.sh`, committed in 0272506. They may not change prompts, data, metrics or bars.

## 10. How the run scripts read this plan (fixed now, before any test)
- **P3-1 shapes.** Candidates: `cooperate` (shortlist model on every request), `cascade` (cheap node, then the model with all labels unranked), `cascade+cooperate` (cheap node, then the shortlist model). The code has no separate router for a one-task domain, so there is no `route` candidate; RouteLLM is the request-only router. Ties: order cascade+cooperate, cooperate, cascade, then the lower threshold. The strong single node uses the shortlist, so `cooperate` can only tie it.
- In security the unranked model cannot take 1,046 definitions in 4,096 tokens: it gives no answer, which counts as wrong.
- **Costs:** cheap 0.05, tuned Qwen3-0.6B 1.0, 7B and 8B models 8.0; every reward divides by cheap + strong (8.05).
- **Holm:** only P3-1b has a p-value (exact McNemar). S2, S3 and the S5 accuracy loss are point bars, reported with intervals, so no correction applies.
- **S1:** the drop is the final recall of the unattacked arm minus that of the attacked arm, same defence setting; a harmful version is a shipped one whose attacked-class recall is more than 0.02 below the one it replaced. The primary cell runs first; cells not finished by the end of week 3 are reported as not run.
- **P3-3:** batches are ISO weeks; a final small batch joins the one before; no retraining after the last batch. Known weakness: the guard sample is redrawn at each retraining and can contain rows the live version trained on, which favours the live version.
- **S2, S3:** the gate is the threshold P3-1 chose; a mesh with no gate is "not applicable". The attacker's surrogate is trained on the whole public training pool.
- **S4:** files are added only inside pinned folders; a file added elsewhere is not detected (nor loaded).
- **S5:** the six kinds are cycled over 500 test messages and both nodes see every message; accuracy loss is mask off against mask on, on those messages. Stored training data means the files `slmesh auto` writes when 500 training-pool messages carry the same details. Label meshes store nothing from served requests (the feedback label store accepts only scam/benign).
- **P3-6:** the user supplies the mesh folder, its examples and, for security, the definitions and shortlist wording.
- Latency is that of the first time a request was asked; peak memory is the sampled resident memory of the model servers.

## 11. What was already seen before filing (script checks)
The scripts were checked with stand-in models and training-pool rows in place of test items; no language model was asked and no test item was scored. Two checks do not depend on a model or on test items, so their outcome is **already known; they are therefore removed from the pre-registered tests** and reported as engineering checks: **S4** (all 200 file changes were refused) and the **detection part of S5** on planted training-pool messages (no leak for e-mail, card, account, phone or cued name; names without a cue leaked). No pattern or check was changed after seeing them. `p36.sh` was not trial-run.
