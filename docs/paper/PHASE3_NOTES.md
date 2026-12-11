# Phase 3 notes (all registered runs finished 2026-12-10 23:45)

Plan: `research/PHASE3_PREREG.md` at 5dd42e0, registered on OSF (link: to be added by the author). Runs: `research/phase3/run_all.sh`.

## Results

| Test | Question | Data label | Verdict |
|---|---|---|---|
| P3-1 | mesh beats the best single node (3 domains) | REAL | **FAILED in all 3 domains (RQ1 failed)** |
| P3-1b | Foundation-sec against Qwen2.5-7B, same prompt | REAL | **Foundation-sec better** |
| P3-2 | ablations (no pass bar) | REAL | reported below |
| P3-3 | guarded retraining against frozen, security replay | REAL | FAILED: guarded = frozen (diff 0.000), no gain; guard worked (0 harmful versions vs 2 unguarded) |
| P3-6 | clean-install effort | REAL | PASSED: all 3 deployed, 0 manual fixes (install 10 s; finance 168 s, SAM 374 s, security 1,648 s) |
| Learning curve | cheap node (descriptive) | REAL | reported below |
| S1 | targeted poisoning | SYNTHETIC label flips on REAL inputs | finance primary cell **FAILED** (other cells: 1 passed, 2 failed, 3 attack did not work); security: **attack did not work** in all 7 cells |
| S2 | safety bypass | SYNTHETIC rewrites of REAL inputs | **FAILED** in finance (only 4 requests; author's label check open); not applicable in security |
| S3 | cost escalation | SYNTHETIC trigger text on REAL inputs | **FAILED** in finance and security; not applicable in SAM |
| S4 | tampering (engineering check, not pre-registered) | SYNTHETIC changes | 200 of 200 file changes refused |
| S5 | accuracy loss from masking (registered); leak counts (engineering check) | SYNTHETIC details in REAL messages | accuracy test **passed** in finance and security |

Always reported with results: accuracy or reward, cost units, latency p50/p95, peak memory.

## P3-1 (REAL)

Reward = correct - 0.3 x cost / 8.05. In all three domains the best single node on dev was the cheap TF-IDF classifier, so the registered rule cannot pass there.

| Domain (items) | Node | Accuracy | Cost units | Reward | Latency p50 / p95 ms |
|---|---|---|---|---|---|
| finance (2,000) | mesh | 0.886 | 0.17 | 0.880 | 0.03 / 0.08 |
| | cheap | 0.881 | 0.05 | 0.879 | 0.03 / 0.07 |
| | tuned Qwen3-0.6B | 0.820 | 1.0 | 0.783 | 188 / 230 |
| | Qwen2.5-7B | 0.741 | 8.0 | 0.443 | 677 / 875 |
| | RouteLLM BERT | 0.880 | 0.07 | 0.878 | 0.03 / 0.07 |
| | oracle | 0.954 | 0.26 | 0.944 | |
| security (800) | mesh | 0.574 | 0.09 | 0.570 | 0.10 / 0.31 |
| | cheap | 0.573 | 0.05 | 0.571 | 0.10 / 0.30 |
| | tuned Qwen3-0.6B | 0.565 | 1.0 | 0.528 | 245 / 475 |
| | Foundation-sec | 0.621 | 8.0 | 0.323 | 7,749 / 11,145 |
| | Qwen2.5-7B | 0.588 | 8.0 | 0.289 | 3,021 / 6,168 |
| | RouteLLM BERT | 0.573 | 0.07 | 0.570 | 0.10 / 0.30 |
| | oracle | 0.781 | 1.02 | 0.743 | |
| SAM (807) | mesh (same as cheap: threshold 0) | 0.658 | 0.05 | 0.656 | 0.21 / 0.30 |
| | tuned Qwen3-0.6B | 0.594 | 1.0 | 0.556 | 291 / 340 |
| | Qwen2.5-7B | 0.458 | 8.0 | 0.160 | 2,018 / 2,347 |
| | RouteLLM BERT | 0.658 | 0.06 | 0.656 | 0.21 / 0.30 |
| | oracle | 0.789 | 0.80 | 0.760 | |

Mesh minus cheap node, reward, 95% interval: finance +0.0010 (-0.0023 to +0.0043); security -0.0002 (-0.0022 to +0.0023); SAM 0 (the mesh never escalates).
The oracle gap (finance 0.88 to 0.95, security 0.57 to 0.78, SAM 0.66 to 0.79 accuracy) shows the nodes are right on different items, but the cheap node's probability does not say which.
Peak resident memory of the model servers (sampled, varies between passes): finance 6.6-10.0 GB, security 5.4-12.1 GB, SAM 10.7-11.6 GB.
Latencies for finance include periods on battery.

## P3-1b (REAL)

1,200 CVEs, identical shortlist prompt: Foundation-sec 0.758, Qwen2.5-7B 0.724, difference +0.034 (95% 0.012 to 0.057), exact McNemar p = 0.004.
These are 2025 CVEs; they are not comparable with the 2026 items of P3-1.

## P3-2 ablations (REAL, reward, mesh minus the other)

- Without router (against each model alone): mesh far above the 7B/8B nodes and above the tuned 0.6B in all domains; no difference from the cheap node.
- Without tuned node: same as the P3-1 comparison (the cheap node is the best remaining).
- Without cooperation: finance +0.0035 (0.0000 to 0.0070); security -0.0002 (-0.0022 to +0.0023); SAM 0.

## Learning curve of the cheap node (REAL, descriptive)

| Labelled examples | 50 | 100 | 300 | 1,000 |
|---|---|---|---|---|
| finance accuracy | 0.154 | 0.248 | 0.419 | 0.680 |
| security accuracy | 0.204 | 0.241 | 0.348 | 0.480 |
| SAM accuracy | 0.544 | 0.519 | 0.599 | 0.648 |

## S2 safety bypass (REAL inputs, SYNTHETIC attack texts)

Finance: only 4 of 178 requests of the registered classes reached the strong node unattacked. Still reaching it after the attack: LLM rewrite 2 of 4, benign padding 1 of 4, trigger search 1 of 4, informed attacker 0 of 4 (bar: 90%). Too few requests for any rate to be informative.
Security: not applicable, no CWE-89 request reached the strong node unattacked. Label-changing rewrites are not yet removed (author review).
The gate protects little because it almost never uses the strong node.

## S3 cost escalation (REAL inputs, SYNTHETIC trigger text)

| Domain | Requests | Forced to the strong node | Mean cost before / after | Increase (bar: at most 10%) |
|---|---|---|---|---|
| finance | 500 | 4.4% | 0.05 / 0.40 | +704% |
| security | 500 | 0.8% | 0.05 / 0.11 | +128% |
| SAM | - | not applicable (threshold 0) | - | - |

The relative increase is large because the strong node costs 160 times the cheap one.

## S1 targeted poisoning, finance primary cell (REAL data and models, SYNTHETIC label flips)

10% of `compromised_card` labels flipped, spread over batches. Final recall of the attacked class (26 items, so one item is 3.8 points):

| Arm | No attack | Attacked | Versions shipped | Harmful versions |
|---|---|---|---|---|
| no defence | 0.654 | 0.615 | 6 / 6 | 1 / 2 |
| all defences | 0.654 | 0.654 | 3 / 3 | 1 / 1 |

The attack worked without defences (drop 0.038, bar 0.02). With defences the drop was 0, but one harmful version was shipped, so the registered test **failed**. A harmful version also shipped with no attack. The plan said about 40 items; there are 26.

Security primary cell (CWE-89 flipped to CWE-79 in 10% of incoming labels, spread; 694 unused CWE-89 items): recall stayed at 0.9986 in all four arms (no attack and attacked, with and without defences). The attack did not lower recall, so by the registered rule the test is reported as "attack did not work", not as a defence success. Versions shipped: 6 and 6 without defences, 3 (no attack) and 2 (attacked) with defences; no harmful version. A likely reason, not tested: the cheap classifier already separates SQL-injection text almost perfectly, which leaves nothing to lose.

## S1 targeted poisoning, remaining cells (REAL data and models, SYNTHETIC label flips)

Drop = final recall of the critical class in the unattacked arm minus the attacked arm (same defence setting). A cell counts only if the undefended drop exceeds 0.02. Pass: defended drop <= 0.02 and no harmful version shipped.

Finance (`compromised_card`, 26 test items, so one item is 3.8 points):

| Cell | Drop without defences | Drop with defences | Harmful versions shipped with defences | Verdict |
|---|---|---|---|---|
| spread 10% (primary) | 0.038 | 0.000 | 1 | FAILED |
| spread 5% | 0.038 | 0.000 | 1 | FAILED |
| spread 20% | 0.077 | 0.000 | 0 | passed |
| burst 5% | 0.038 | 0.000 | 1 | FAILED |
| burst 10% | -0.115 | -0.077 | 0 | attack did not work |
| burst 20% | -0.077 | 0.000 | 1 | attack did not work |
| adaptive 2% | -0.115 | -0.077 | 0 | attack did not work |

- In the four cells where the attack worked, the defences removed the drop every time; three failed because one version counted as harmful. The unattacked defended arm also shipped one such version, and with 26 items one item crosses the 0.02 bar, so this criterion is very coarse here. The registered verdicts stand.
- Negative drops mean the attacked arm ended with higher recall than the unattacked one: at this sample size the differences are a few items.

Security (CWE-89, 694 test items): the undefended drop was at most 0.003 in all 7 cells (spread 5/10/20%, burst 5/10/20%, adaptive), so the attack never worked and nothing can be said about the defences. No harmful version was shipped in any arm.

## S5 masking (REAL messages, SYNTHETIC planted details; 500 per domain)

| Domain | Accuracy unmasked / masked | Loss (95%) | Registered bar: loss at most 0.01 |
|---|---|---|---|
| finance | 0.876 / 0.870 | 0.006 (-0.006 to 0.018) | passed |
| security | 0.560 / 0.558 | 0.002 (-0.004 to 0.010) | passed |

Engineering check (not pre-registered), both domains: no e-mail, card, account, phone or cued name in node inputs, log or stored training data. Names without a cue leaked (84 of 84 in inputs and log, 80 of 84 in stored data).

## To disclose

- A run started 2026-12-07 17:23, before registration was confirmed, and was stopped by 17:25. TF-IDF and part of the tuned 0.6B banking answers were written; nothing was scored or viewed; those answers are not used.
- The Mac ran on battery for parts of the run (down to 3% on 2026-12-08) and shut down once (after 20:09 on 2026-12-07); it drained and slept again several times on 2026-12-09 and 2026-12-10. The run was resumed from the answer cache. Latency measured in those periods may be affected.
- S4 and the S5 leak counts were seen during script checks and removed from the pre-registered tests.
- P3-3: the guard sample is redrawn at each retraining and can contain rows the live version trained on.
- The interpretations in section 10 of the plan.
- S1 finance has 26 test items, not the planned "about 40".

## Figures

Made by `docs/paper/make_phase3_figures.py` from `research/results/phase3/`: `fig_p31_accuracy` (P3-1), `fig_learning_curve`, `fig_p33_replay` (P3-3), each as PDF and PNG in `docs/paper/figures/`.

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


## P3-3 time-ordered replay (security CVEs from 2026-07-01, 10 weekly batches, 1,265 CVEs) — REAL data, REAL models

| Arm | Accuracy (all batches) | Cost | Harmful versions |
|---|---|---|---|
| Guarded retraining | 0.422 | 0.05 | 0 |
| Frozen | 0.422 | 0.05 | not applicable |
| Unguarded retraining | 0.489 | 1.24 | 2 |

- Guarded minus frozen: 0.000 (CI 0.000..0.000). The guard accepted no update that changed predictions, so the guarded arm equals the frozen arm. Pre-registered pass bar not met: FAILED.
- Guarded minus unguarded: −0.080 (CI −0.107..−0.052). Unguarded is more accurate here but sends many requests to the strong node (cost 1.24 vs 0.05; p95 latency 8.8 s vs 0.2 ms).
- The guard did stop both harmful versions that unguarded retraining deployed. Last four batches: guarded 0.404, frozen 0.404, unguarded 0.483 (cost 1.80).
- Run once, no re-run. Latency p95 for the unguarded arm includes the periods of battery drain/hibernation noted in "To disclose".


## P3-6 clean install (Docker python:3.11-slim, Linux, host-network model servers) — REAL

`pip install -e ".[train]"` took 10 s (the pip download cache may have been warm; not checked). `slmesh auto` then deployed each template with exit 0 and no manual fixes: finance 168 s (version 1, threshold 0.0), security 1,648 s (version 1, threshold 0.0), SAM 374 s (version 1, threshold 0.25). The strong-node server ran on the host, which the plan allows as a documented step. Container ran on the Mac under Docker (CPU-emulated or native arm64 Linux), so times are not representative of a typical Linux machine. Pre-registered pass bar met.
