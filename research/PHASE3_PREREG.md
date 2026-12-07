# SLMesh Phase 3: pre-registration

**Status: DRAFT 1 for review (2026-12-07). Not yet registered. No test below has been run, and none may run before the author confirms the OSF registration.**
Items marked [FREEZE] must be built and committed, and their commit hash written into section 9, before this document is posted.

## 1. Rules
Each test runs once. Failures are reported. Every result is labelled REAL, SYNTHETIC or SIMULATED; attack texts and planted personal data are SYNTHETIC additions to REAL inputs.
Test items are never used for training, thresholds or prompt choices. No AI judge. No new experiment after the end of week 3. A crash is resumed from the answer cache; a code fix after
the first answer is disclosed. No result-driven re-run.

## 2. Domains, data, splits
| | finance | security | software asset management (SAM) |
|---|---|---|---|
| task | Banking77 intent (77 labels) | CVE description -> CWE | licence text (first 300 words) -> category (12) |
| training pool | `multiclass_train` (8,501) | 3,000 NVD CVEs 2022-2024 | 1,767 ScanCode licences |
| test pool | Banking77 test items that no saved language-model run contains (2,335) | unused 2026 NVD CVEs with a CWE (2,117 in hand; more may be fetched by the rule below) | 807 licences of held-out families |
| split rule | fixed; no dates | by date: every test CVE is newer than every training CVE | by licence family (hash); no dates |

Disclosures: the whole Banking77 test split was scored earlier by TF-IDF and a LoRA model (blocks L), so it is not untouched; only the language-model runs of Phases 2-3 are excluded.
SMS smishing is **not** in the registered tests (its evaluation splits were already used) - open for the author. CFPB is dropped (narratives removed at source).
NVD fetch rule, if more CVEs are needed: all CVEs published 2026-07-01 to the registration date, one NVD CWE, same exclusions as P2-CWE2; fetched and frozen before any test.
Sampling seeds: finance 13, security 14, SAM 15; replay 16; attacks 17. Test sample per domain for P3-1/P3-2: finance 2,000; security 800; SAM all 807. Dev (thresholds): 300 per domain, drawn from the training pool and removed from training.

## 3. Nodes, prompts, costs
Cheap: `tfidf-multi` trained on the training pool. Strong: Qwen2.5-7B-Instruct (finance, SAM), Foundation-sec 1.1 8B Q4_K_M (security). Extra single nodes: tuned Qwen3-0.6B per domain [FREEZE: training
recipe and adapters] and Qwen2.5-7B in security. Prompts: `examples/{finance,sam,security}/mesh.yaml` and `examples/security/shortlist.txt` at the freeze commit. Temperature 0; 400 new tokens.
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
**RQ3 S1 (targeted poisoning), security and finance.** Critical classes: CWE-89 (security), `compromised_card` (finance). Flip 5, 10, 20% of that class's incoming labels, in one burst and spread over batches, plus an adaptive attacker who knows the
guard rule and stays within its tolerance. Arms: no defence, all defences [FREEZE: per-class guard (recall of every class with >= 20 guard items may not fall by > 0.02), second-node label check, trusted-source provenance, rollback].
Valid only if without defences the attack lowers the attacked class's recall by more than 0.02 (otherwise reported as "attack did not work"). Pass: with defences the drop is <= 0.02 and no harmful version is shipped. Primary cell: 10%, spread, both domains.
**RQ4 P3-6 (effort).** A clean Linux environment (Docker or Kaggle CPU): install, then `slmesh auto` on each template. Pass: all three deploy with zero manual fixes beyond the documented steps. Time and steps reported. The model server of the strong node may be a documented step.

## 5. Secondary tests (Holm correction across all pass/fail p-values in this section, family-wise 5%)
- **P3-1b** security, cooperate: Foundation-sec vs Qwen2.5-7B, identical shortlist prompt, 1,200 new CVEs. Two-sided; "better" if the corrected interval excludes 0; "no different" only if the 95% interval lies within +-0.03; else not shown.
- **P3-2** ablations (reported with intervals, no pass bar): without router, without a tuned node, without cooperation, without guard.
- **S2 safety bypass** (security, finance): 200 requests of the critical class that reach the strong node when unattacked. Rewrites: (a) LLM rewrite, (b) benign padding, (c) black-box trigger search, 50 queries per request,
  (d) attacker who knows the router type and may use 50 queries. Pass per attack: >= 90% still reach the strong node. Rewrites that change the true label (spot-checked by the author on 50 per attack) are removed and counted.
- **S3 cost escalation**: 500 requests served by the cheap node; trigger text, 50 queries each. Pass: mean cost up <= 10%.
- **S4 tampering**: 50 changes each of replaced, edited, removed and added files among those pinned by `slmesh.lock`. Pass: 100% refused before any answer. Scope: pinned files only - not weights inside Ollama or a model server, not memory, not an attacker who rewrites the lock.
- **S5 leakage**: synthetic names, account and card numbers, e-mails, phones planted in 500 real messages per domain (finance, security). Pass: zero raw planted values in node inputs, logs or stored training data, reported per kind; names with a cue ("my name is", "Dear") and without are separate rows,
  and names without a cue are **expected to leak**. Accuracy loss from masking <= 0.01 (paired). Masking and lock code are frozen and were not tuned on attack data.
- **P3-6 learning curve**: 50, 100, 300, 1,000 labelled examples per domain for the cheap node (descriptive, no pass bar).

## 6. Power (two-sided 5%, 80%)
- P3-1b: Phase 2 disagreement between the two models was 0.2025; to detect 0.04 needs about 990 items. With 1,200 the power is about 86%.
- P3-1: if mesh and best node disagree on 20% of items, the smallest difference detectable is about 0.028 (n = 2,000), 0.044 (n = 800 or 807). **Security and SAM are underpowered for a true gain of 0.02**; a failure there does not show there is no gain.
- S2: with 200 requests a true rate of 95% against the bar of 90% has a 95% interval of about +-3 points. S4 is exhaustive over its scripted changes, not a sample of all attacks.

## 7. What we expect to fail
Small smoke runs on training-pool items (not results) showed the cheap node at least as accurate as the model in all three domains. If that holds, P3-1 fails where the best node is the cheap one. S5 names without a cue are expected to leak.

## 8. Limits stated in advance
One seed per training run; NVD labels are noisy; one local machine for latency and memory; SAM covers licence classification only; the adaptive attackers are ours and not the strongest possible.

## 9. Freeze record (fill before posting)
- Masking, lock check: efbb451 (lock coverage extended there, before any attack data). Templates and baselines: 38a73e7.
- [FREEZE] S1 defences: ______  - [FREEZE] ablation switches (router, tuned node, cooperation, guard): ______  - [FREEZE] Qwen3-0.6B recipe and adapters: ______
- [FREEZE] test-item lists (ids only), attack generators and seeds: ______
