# Phase 3 notes (in progress: no result has been scored)

Plan: `research/PHASE3_PREREG.md` at 5dd42e0, registered on OSF (link: to be added by the author). Runs: `research/phase3/run_all.sh`.

## Results

| Test | Question | Data label | Verdict |
|---|---|---|---|
| P3-1 | mesh beats the best single node (3 domains) | REAL | pending |
| P3-1b | Foundation-sec against Qwen2.5-7B, same prompt | REAL | pending |
| P3-2 | ablations (no pass bar) | REAL | pending |
| P3-3 | guarded retraining against frozen, security replay | REAL | pending |
| P3-6 | clean-install effort | REAL | pending |
| Learning curve | cheap node (descriptive) | REAL | pending |
| S1 | targeted poisoning | SYNTHETIC label flips on REAL inputs | pending |
| S2 | safety bypass | SYNTHETIC rewrites of REAL inputs | pending (needs the author's label check) |
| S3 | cost escalation | SYNTHETIC trigger text on REAL inputs | pending |
| S4 | tampering (engineering check, not pre-registered) | SYNTHETIC changes | pending (outcome seen in dry check) |
| S5 | accuracy loss from masking (registered); leak counts (engineering check) | SYNTHETIC details in REAL messages | pending |

Always reported with results: accuracy or reward, cost units, latency p50/p95, peak memory.

## To disclose

- A run started 2026-12-07 17:23, before registration was confirmed, and was stopped by 17:25. TF-IDF and part of the tuned 0.6B banking answers were written; nothing was scored or viewed; those answers are not used.
- The Mac ran on battery for parts of the run and shut down once (after 20:09 on 2026-12-07); the run was resumed from the answer cache. Latency measured in those periods may be affected.
- S4 and the S5 leak counts were seen during script checks and removed from the pre-registered tests.
- P3-3: the guard sample is redrawn at each retraining and can contain rows the live version trained on.
- The interpretations in section 10 of the plan.

## Comparison with related work

From `PHASE3_LIT.md`. MSDA and VADER were read as abstracts only: "not in abstract" does not mean absent from the paper.

| | SLMesh | MSDA | VADER | RouteLLM | RerouteGuard |
|---|---|---|---|---|---|
| Read | own work | abstract only | abstract only | full text | full text |
| Goal | accuracy and cost per domain, gated retraining | access governance for enterprise knowledge | valid DSL generation | cost/quality routing | defence of LLM routers |
| Arrangement | cheap classifier and small models (cascade, shortlist) | router, domain and security agents | role pipeline with validation and repair | strong/weak model pair | filter before the router |
| Learns after deployment | yes, behind a guard | not in abstract | not in abstract | no | no |
| Adversarial evaluation | S1-S3 (results pending) | not in abstract | not in abstract | not reported in our notes | rerouting attacks and defence |
| Access control | none | declarative policies | not in abstract | none | none |
| Evaluation data | Banking77, NVD CVEs, ScanCode licences | enterprise prompts, sizes not in abstract | 30 small models, DSL tasks | Chatbot Arena; MMLU, MT Bench, GSM8K | MMLU, GSM8K, MT-Bench, jailbreak prompts |
