# SLMesh research plan (short version)

End-to-end overview: [`docs/PROJECT_OVERVIEW.md`](../docs/PROJECT_OVERVIEW.md).

This is the forward plan for **research** (`research/` only; the tool never imports it). The full experiment log, with every
pre-registration, result and correction, is [`PLAN.md`](PLAN.md). The tool plan is separate:
[`docs/TOOL_PLAN.md`](../docs/TOOL_PLAN.md). Last updated 2026-11-21.

## Question

Can a mesh of small specialist models, coordinated by a router, match one large model at a fraction of the cost, and
can the mesh keep learning from feedback without getting worse when the world changes?

## Rules for research

- Pre-register each experiment in `PLAN.md` and commit it before the run: setup, one run, fixed success criteria.
  No re-runs or setting changes after seeing results. Follow-ups that are motivated by results are disclosed as such.
- Never present simulated or synthetic numbers as real. Every result says SYNTHETIC or REAL.
- Gate paid sweeps on tokens, cost and structure, never on accuracy at small n.
- Test data is scored once and never trained on or used to pick settings.
- New datasets, scripts and results go in `research/`. Caches, adapters and logs go in `~/slmesh-work/` (the repo is in
  iCloud and evicts files when the disk is low).

## Models used in research

| Model | Role | Trained? |
|---|---|---|
| TF-IDF + logistic regression | Yardstick (baseline) on every task; also the tool's `tfidf-lr` node | Yes, seconds on CPU |
| Qwen3-0.6B + LoRA (mlx-lm) | Main small model | Yes, one adapter per task (6 so far in block L) |
| Hashing n-gram SGD learner | Online-learning and drift tests | Yes, updated online |
| llama3.1:8b (Ollama) | Writes the text of the synthetic sets | No, and never scored |
| Security 8B, big generalist | Second / third cascade stages (smishing blocks) | No, used as is |

## Where things stand

| Block | Data | Finding (details in `PLAN.md`) |
|---|---|---|
| A–E | Simulated and early real runs | Small-model stated confidence was nearly useless for routing |
| F–G | REAL smishing SMS | TF-IDF matches the 8B security model at about 1/80 of the cost; a TF-IDF-first cascade was the best cheap arm (0.975 vs 0.942, small test) |
| H | REAL smishing | Per-batch online updates to TF-IDF did not help; full retraining did |
| I–K | REAL smishing | LoRA Qwen3-0.6B was the best single arm; no cascade beat it on this easy corpus |
| L | SYNTHETIC SAM and finance | TF-IDF is weak on rule tasks; LoRA v2 passed dev but not held-out families or drift |
| L3–L4 | SYNTHETIC | Guarded online learning recovers finance drift but not SAM; 1:1 replay did not fix SAM |
| L5 | REAL Banking77 | Security view: held-out-intent macro-F1 0.741 vs TF-IDF 0.685 (passes). 77-way: 0.884 vs TF-IDF 0.888 (fails the bar; within one standard error, so roughly tied) |
| L6 | REAL Banking77 security | TF-IDF-first cascade passes both criteria: test acc 0.994 vs LoRA 0.993 with only 2.6% sent to LoRA; held-out-intent macro-F1 0.733 vs LoRA 0.741 (within the 0.02 bar) |
| L7 | REAL Banking77 security (simulated label noise) | Guarded scheduled retraining learns from clean labels (0.689 → 0.949, equal to full training). With 20% wrong labels the guard let a worse version through in 2 of 5 orders (criterion 2 fails); guarded ≥ unguarded (0.792 vs 0.780) |
| L8 | REAL Banking77 security (simulated label noise) | Stronger-guard follow-up to L7 (1,000-item trusted guard, tol 1/n, 10 orders): never accepted a worse model, but only by rejecting almost every update (noisy: 0 of 140 accepted). Criterion 3 fails (0.689 vs 0.734 unguarded). The acceptance rule, not guard size, looks like the limit |
| L9 | REAL Banking77 security (simulated label noise) | Paired-bootstrap rule on guard macro-F1, 20 orders: 1 bad acceptance in 20 noisy orders (criterion 1 fails); 0.790 vs 0.745 unguarded under noise. Not better than the tool's current rule (0.798). No rule tested guarantees "never worse"; every guard helps on average by about 0.05 |
| L10 | REAL Banking77 | Multi-seed check of L5 (seeds 0–2). Criteria 1 and 3 met; 77-way mean accuracy 0.8937 is tied with TF-IDF (0.888): just under the 0.894 "ahead" line. Security unseen-intent macro-F1 0.741 / 0.718 / 0.762 |
| L11 | REAL Banking77 | Seeds 3–4 for both views (result-motivated: the security spread was 4.4 points). Done over seeds 0–4: criteria 1 and 3 met, 77-way mean 0.8882 tied; unseen-intent F1 0.718–0.787 (mean 0.745, 95% [0.708, 0.782]); not clearly above the stronger full-train TF-IDF (0.737) |
| L12 | REAL SMS | mlx-lora vs peft-lora on the smishing guard: base scorers agree on 97/100 (A1 missed by one item), trained adapters agree on 87/100 and peft is worse on the guard (0.84 vs 0.97); B1 and B2 not met, cause open |
| L13 | REAL SMS | Diagnostic of the L12 gap: bf16 inference and bf16 training are not the cause (float32 gives 0.84 and 0.83); a second peft seed gives 0.90. Seed noise is large; peft vs mlx not resolved with 2-3 runs on 100 items |
| M0 | REAL SMS | Router headroom check (descriptive): on the recorded smishing runs `small` is within 0.005 reward of a perfect router (another route is better on 2 of 600 messages), so an RL router experiment there would be uninformative; need a task with a weak first stage |
| M1 | REAL Banking77 | Router headroom on unseen intents (LoRA 0.6B vs qwen2.5:7b): gate PASSED, H = 0.09–0.11 over 5 seeds (always-big 0.816, oracle 0.91–0.93 at cost ~2); a confidence cascade already beats always-big, so a trained router must beat a held-out-tuned threshold |
| M2 | REAL Banking77 | Trained-router experiment, cross-fitted by intent (6 folds). Stage 0 DONE, gate passed (pooled headroom 0.062). Stage 1 DONE; ROUTER LINE CLOSED 2026-11-25 (stage 2 not run, RQ5 unanswered; the Agent Lightning integration was implemented afterwards at the user's request; on 2026-11-29 it ran training steps on toy tasks with no measured improvement, so there is no result): C1 NOT MET, TF-IDF router 0.914 vs tuned threshold 0.921 (diff −0.006, CI −0.029 to +0.011); LinUCB 0.901; threshold best of all (cost 2.5); spend gate passes (0.051 headroom left) but stage 2 needs your approval and a cost cap, and I would not expect it to win |
| L14 | REAL Banking77 security (simulated label noise) | A second node (Cisco Foundation-sec) as a check on training labels. Stage 0 gate PASSED (2026-11-29): false alarms 0.4%, security recall 0.56 familiar / 0.56 unseen (unseen interval reaches below the 0.50 bar). Stage 1 (2026-11-29): NOT SHOWN TO WORK as registered: stable macro-F1 +0.073 over the current safeguard under 20% noise (met) and learns under drift (met), but one harmful acceptance in 20 orders (S2 not met); under drift it is below plain retraining (-0.046) |
| L15 | REAL Banking77 security (simulated label noise) | Second attempt at L14 (a fuller prompt for the Cisco checker). Run once 2026-12-01: GATE NOT PASSED, loop not run, line stopped. The choice rule picked the old prompt (the fuller prompts caught more, 0.84 to 0.95 on DEV, but raised false alarms to 3.5% and 7.6%, over the 2% cap); fresh-data recall 0.55 familiar / 0.59 new intents against bars of 0.75 / 0.70. One prompt's answers were all unparsed because of a stray `<|im_end|>` tag (disclosed) |
| L16 | REAL CTIBench (MCQ 2,500; RCM 2 x 1,000; VSP 1,000), fresh 2026 NVD CVEs, MMLU look-alikes | REGISTERED 2026-12-01; stage 1 run once, scored 2026-12-04: NOT SHOWN (V1 holds: +0.16 MCQ, +0.13 CWE over the parent; V2 fails: +0.01 MCQ over Qwen, +0.10 CWE; contamination check met). Stage 2 run once: R1 met (0.997 of CTIBench to Cisco), R2 not met (0.065 of non-security, cap 0.02); LoRA arm not run. Is Cisco Foundation-sec 1.1 a worthwhile specialist node on cyber-threat-intelligence tasks? (a) Cisco against its parent Llama-3.1-8B-Instruct (main) and Qwen2.5-7B, exact scoring, power computed, a fresh-CVE contamination check; (b) the topic router and the end-to-end mesh; optional tuned Qwen3-0.6B LoRA arm. Final: no edge means the Cisco line stops |
| L17 | REAL new 2026 NVD CVEs, MMLU, Banking77, Dolly, SMS ham, CTIBench MCQ | REGISTERED 2026-12-04. Follow-up to L16 (†): route only CVE-to-CWE mapping to Cisco, rest to Qwen2.5-7B; A: Cisco beats Qwen on 2,000 new CVEs; R1/R2 routing, run first as a gate. SHOWN (run once, 12-05): Cisco 0.518 vs Qwen 0.390 on CWE, +0.128 [0.105, 0.152]; R1 1.000, R2 0.0036. |
| L18 | REAL new 2026 NVD CVEs, MMLU, Banking77 test, Dolly, SMS ham | REGISTERED 2026-12-05. `slmesh auto` end to end: trained Qwen3-0.6B router vs TF-IDF topic router, skill-table bandit, best single node, oracle; security recall >= 95%, misroute <= 2%, reward gain >= 0.02. NOT SHOWN (run once, 12-05; two disclosed code fixes before any number, one scoring-script fix after the answers and before any score): trained router sent 1.7% of security to sec, 0.2% of other; reward 0.502 vs TF-IDF 0.539 (-0.037 [-0.068, -0.007]). TF-IDF at its 0.02 threshold also sent 44.7% of non-security to sec (SMS ham 96%, Dolly 81%). |

Open caveat: the 100-item synthetic review file (`synth/review_100.csv`) has not been hand-labelled, so the synthetic labels are
rule-assigned and not hand-verified.

## Next research steps (in order)

1. ~~Run L6~~ done: passes (see table).
2. ~~Run L7~~ done: learns with clean labels; not safe with noisy labels yet. Candidate next test (not registered): a larger
   guard set or a stricter acceptance rule, judged on the same "never gets worse" bar. Now registered as **L8**
   (1,000-item trusted guard, tol 1/n, 10 orders); run: safe only by not learning. Next candidate (not registered): a
   different acceptance rule, such as a paired comparison of guard macro-F1 with a confidence bound. Now registered as
   **L9** (paired bootstrap on guard macro-F1, 20 orders); run: no better than the tool's current rule. The guard
   question is closed for now: guards help on average but do not guarantee no regression.
3. **Hand-check the synthetic labels** (user task: fill `review_100.csv`). Until then synthetic results stay provisional.
4. **SAM drift.** The guard rejects SAM updates through interference, not label conflicts. Candidate next test (not
   registered): scheduled full retraining with the guard, which block H also points to.
5. **Multi-seed check** of the main LoRA results: registered as **L10** (Banking77, seeds 0–2).
6. **Later:** a real big model for escalation. E5, an RL router via Agent Lightning, is closed (block M2).

## What research hands to the tool

Each tool step in `docs/TOOL_PLAN.md` waits for a named research result: L6 gates the cascade threshold helper and docs, L5
gates multi-class judges, and step 4 above gates scheduled retraining for `tfidf-lr`.
