# SLMesh: research-paper brief for a writing agent

Prepared 2026-11-29 from the project's records. Part 1 (this part) is a guide. Appendix A is the full experiment log, copied
verbatim from `research/PLAN.md`. **Where Part 1 and Appendix A or a result file disagree, the result file wins, then Appendix A.**

## 0. Rules for the writer (do not break these)

1. Label every result REAL, SYNTHETIC or SIMULATED. Never present simulated or synthetic numbers as real.
2. Experiments L2 to L16, M1 and M2 were pre-registered and run once. Report each criterion's verdict as registered,
   including failures. Say which follow-ups were motivated by earlier results (L2, L4, L8, L9, L11, L13, L14, L15, L16 are).
3. Blocks A to K and M0 were not pre-registered in that form (K's protocol was fixed in advance in block J). Call them
   exploratory or descriptive.
4. Do not invent citations, numbers, baselines or experiments. Verify every reference before citing it.
5. Banking77's "security vs other" grouping is ours, not part of the dataset. Say so wherever it is used.
6. Do not claim novelty that has not been checked against the literature. TF-IDF-first cascades and confidence-threshold
   routing are well known.

## 1. What can honestly be claimed

**The working title in the repo, "Learning to Route a Heterogeneous Small-Model Mesh from Implicit User Feedback", is not
supported by the evidence.** No real user feedback was ever collected, and no learned router beat a tuned threshold. Retitle.

Suggested framing: an empirical, mostly negative study of when routing and self-training help in a mesh of small models.
Example title: *When Does Routing Help? Cheap Baselines, Confidence Thresholds and Guarded Self-Training in a Small-Model Mesh*.

| # | Claim | Strength | Evidence |
|---|---|---|---|
| C1 | Stated confidence of small LLMs was near-useless for routing; a probability read from label logits, or TF-IDF's, was usable | Moderate; two small datasets | A, E, F, G, J, K |
| C2 | A cheap TF-IDF-first cascade matches the stronger model at a small escalation rate on in-distribution data | Good on Banking77 (pre-registered); replicates G | L6, G |
| C3 | On an easy corpus, one fine-tuned 0.6B model beat every cascade built around it | Moderate; easy corpus | K |
| C4 | A 0.6B LoRA beats the registered TF-IDF (0.685) on unseen security intents in 5 of 5 seeds, but is NOT clearly better than a stronger full-train TF-IDF (0.737) | State both halves | L5, L10, L11 |
| C5 | On 77-way Banking77 the 0.6B LoRA is tied with TF-IDF | Good (5 seeds) | L11 |
| C6 | Scheduled guarded retraining learns as well as full training from clean labels | Good, one dataset, TF-IDF only | L7 |
| C7 | No tested acceptance rule was both free of harmful updates and still learning under 20% random label noise; the gain over no guard depended on the rule (-0.045 to +0.058 macro-F1) | Good as a negative result; noise simulated | L7, L8, L9 |
| C8 | Router headroom is absent when the first stage is near-perfect and present under intent shift | Descriptive (M0), registered (M1, M2 stage 0) | M0, M1, M2 |
| C9 | No cheap text-only learned router beat a dev-tuned confidence threshold under shift | Registered, one run | M2 stage 1 |
| C10 | A second model vetoing training labels raised familiar-test macro-F1 by 0.073 under 20% random flips, but the registered verdict is NOT SHOWN TO WORK (one harmful update) and it was worse than no check on new intents | Registered, one run; state the verdict with the gain | L14 |
| C11 | A second attempt with a fuller Cisco prompt did not pass its registered gate: fresh-data security recall 0.55 familiar / 0.59 new intents against bars of 0.75 / 0.70; fuller prompts caught more but raised false alarms to 3.5% and 7.6% (cap 2%); loop not run | Registered, one run; second attempt, say so; P2's all-unparsed answers are a parser fault | L15 |
| C12 | Foundation-sec 1.1 8B beat its parent Llama-3.1-8B on CTIBench (multiple choice +0.161, CWE +0.135; held on 500 newer CVEs) but not Qwen2.5-7B on multiple choice (+0.010; CWE +0.096); the topic router sent 99.7% of CTIBench items and 6.5% of held-out non-security items to it (cap 2%); registered verdict NOT SHOWN | Registered, one run; state the verdict with the gains; the routed-mesh figure (0.637 against 0.618) is reported only, no interval | L16 |

**Must NOT be claimed:** that RL routing was evaluated (it was not); that Agent Lightning improves anything; that the system
learns from implicit feedback in practice; that guards make learning safe; that SLM meshes beat large models in general;
that results hold for production traffic; that `peft-lora` is equivalent to `mlx-lora` (not established, L12 and L13).

## 2. Research questions and their status

| RQ | Question | Status |
|---|---|---|
| RQ1 | Does a small-model mesh match a big model's accuracy at lower cost? | Partly: on smishing and Banking77, cheap arms matched or beat the stronger model; the "big" models used were weak local ones |
| RQ2 | Does a learned router beat a tuned rules cascade? | Mostly no (G, K, M2). One exploratory exception (F) driven by a weak escalation model |
| RQ3 | Robustness to noisy implicit feedback | Only simulated random label flips on retraining (L7 to L9); implicit feedback itself not studied on real data |
| RQ4 | Router staleness under drift, and online recovery | Synthetic and simulated only (L3, L4: finance recovered, the SAM policy flip did not) |
| RQ5 | Does an RL LLM router beat a bandit and a cascade? | **Unanswered.** M2 stage 2 was never run |

## 3. System (for the method section)

SLMesh: one OpenAI-compatible endpoint over several small models. A planner picks a route (`small`, `sec`, `big`,
`small>sec`, cascade, gated) per message; judge nodes return a verdict and confidence; later steps act or explain.
Feedback goes back as rewards and labels. Retraining is gated by a guard set, with numbered versions, rollback and a lock
file of hashes. Backends: Ollama, OpenAI-compatible servers (llama.cpp, mlx_lm, vLLM, SGLang), in-process TF-IDF, simulated.
Trainers: `tfidf-lr`, `mlx-lora`, `peft-lora`, `agl-rl`. Details: `docs/PROJECT_OVERVIEW.md`, `docs/architecture.md`.
Run in this project: Ollama, llama.cpp and mlx_lm on Apple silicon. SGLang was never run; vLLM only inside the verl attempt.

Reward (`RewardConfig` default): correct +1, missed scam −1, false alarm 0, minus 0.3 × cost/40. Implicit events:
accepted +1, reported +1, dismissed +0.3, undone −1, minus cost. Cost units are relative card values, not money or energy.

## 4. Data

| Data | Type | Size and use | Notes |
|---|---|---|---|
| Mishra and Soni SMS Phishing (Mendeley, doi 10.17632/f45bkkt8pr.1) | REAL, CC BY 4.0 | 5,971 messages; train/test/guard/dev/eval2 slices (test 120, guard 100, dev 200, eval2 600) | Easy: scam and ham differ in style; some label noise |
| Banking77 (PolyAI) | REAL, CC BY 4.0 | 10,003 train, 3,080 test, 77 intents. Security view: 8,400 train, 100 guard, 2,799 test, 1,236 unseen-intent (7 intents) | Security grouping is ours |
| Router folds | derived from Banking77 | 6 folds by intent, 13,078 messages, `research/data/banking77_v1/router_folds.json` | seed 20261124 |
| SAM and finance rule sets | **SYNTHETIC** | train 241/185, guard 131/115, held-out families 95/83 | Text written by llama3.1:8b; **labels never hand-checked** |
| 91-item scam set | **SYNTHETIC** | early pilots | |
| Simulator | **SIMULATED** | pipeline checks only | Did not predict real behaviour (E) |

Models: Qwen3-0.6B (base and LoRA, `mlx-community/Qwen3-0.6B-bf16`), Foundation-sec 1.1 8B Q4, Qwen2.5-7B-instruct,
llama3.1:8b (text generation only, never scored). Hardware: one Apple-silicon Mac, 32 GB.

## 5. Headline numbers (check each against the named file in `research/results/`)

**L11, five seeds (REAL).** Security test accuracy 0.9925 (SD 0.0013, 95% [0.9909, 0.9940]) vs TF-IDF 0.986. Unseen-intent
macro-F1 0.7453 (SD 0.0299, [0.7082, 0.7824]; range 0.718 to 0.787) vs TF-IDF 0.685 (registered) and 0.737 (stronger,
descriptive). 77-way accuracy 0.8882 (SD 0.0129, [0.8722, 0.9042]) vs 0.888. Files `banking77_lora_*.json`.

**L6 cascade (REAL), threshold 0.81 chosen on training data.** Test (n=2,799): TF-IDF 0.986/0.931, LoRA 0.993/0.969,
cascade 0.994/0.971 (accuracy/macro-F1), 2.6% sent to LoRA. Unseen intents (n=1,236): TF-IDF 0.803/0.685, LoRA 0.807/0.741,
cascade 0.826/0.733, 12.9% sent. Both criteria met. File `block_l6_cascade.json`.

**K (REAL, eval2 n=600).** Accuracy/miss/false alarm: LoRA 0.983/0.005/0.022 (cost 1.0); TF-IDF 0.950/0.090/0.030 (0.05);
8B security 0.882/0.015/0.170 (8.0); LoRA-first cascade 0.982/0.005/0.025 (1.04). Files `real-sms-v1/cascade/`.

**G (REAL, test n=120, tiny).** TF-IDF-first cascade 0.975 accuracy, cost 1.7, vs security 8B 0.942, cost 8.0.

**Guards (REAL data, SIMULATED 20% label flips), final test macro-F1.** L7 (5 orders): static 0.689, unguarded 0.780,
guarded 0.792, 2 orders accepted a worse model; clean 0.949 equals full training. L8 (10 orders): 1,000-item guard at
tol 0.001 gives 0.689 noisy (accepted nothing) vs unguarded 0.734. L9 (20 orders): unguarded 0.745, current rule 0.798,
paired-bootstrap rule 0.790 (1 bad acceptance). Files `block_l7_*.json` to `block_l9_*.json`.

**M1 (REAL).** Headroom over the best fixed route 0.092 to 0.110 over 5 LoRA seeds; always-big 0.816; oracle 0.908 to 0.927.

**M2 stage 0 (REAL, 13,078 messages).** Reward: small 0.9097 (scam recall 0.535), big 0.8731 (0.893), oracle 0.9716
(0.905, cost 1.24). Headroom 0.0619; at least 0.03 in 5 of 6 folds; gate passed. File `block_m2_stage0.json`.

**M2 stage 1 (REAL; 95% cluster bootstrap over 77 intents, difference to threshold).**

| Router | Reward | Cost | Scam recall | Difference [95% CI] |
|---|---|---|---|---|
| dev-tuned confidence threshold | 0.9208 | 2.53 | 0.702 | reference |
| TF-IDF router | 0.9144 | 1.47 | 0.599 | −0.006 [−0.029, +0.011] |
| always small | 0.9097 | 1.00 | 0.535 | −0.011 [−0.037, +0.010] |
| LinUCB | 0.9012 | 2.14 | 0.578 | −0.020 [−0.044, +0.001] |
| always big | 0.8731 | 8.00 | 0.893 | −0.048 [−0.085, −0.002] |
| oracle (upper bound) | 0.9716 | 1.24 | 0.905 | |

Criterion C1 (a learned router beats the best baseline by 0.03) NOT MET. LinUCB used SMS-specific features, which limits what
its result says. File `block_m2_stage1.json`.

**L3 and L4 (SYNTHETIC).** Guarded online learning: finance drift accuracy 0.33 to 0.86; SAM 0.18 to 0.18 (guard rejected all
updates). Replay at 1:1 did not fix SAM. Note the logged correction after L3: the cause is interference, not guard labels.

**L12 and L13 (REAL, 100 items).** mlx-lora guard accuracy 0.97 and 0.92; peft-lora 0.84, 0.83, 0.90. Equivalence not
established; bf16 ruled out as the cause; seed noise is large.

**L14 (REAL data, SIMULATED 20% label flips), 20 orders, final macro-F1 familiar / new intents.** No check 0.806 / 0.827;
Cisco check 0.879 / 0.781; Cisco's own labels 0.852 / 0.749; small-model check 0.689 / 0.460 (never updated). Orders with a
harmful update on the familiar test: 4, 1, 1, 0. Better (+0.073, CI 0.057 to 0.089) met; no harmful update NOT met; learns
new intents met. Files `block_l14_gate.json`, `block_l14_loop.json`.

**L16 (REAL CTIBench, NVD and MMLU).** Accuracy, Foundation-sec / Llama-3.1-8B / Qwen2.5-7B: multiple choice 0.636 / 0.475 / 0.626;
CTI-RCM 0.704 / 0.573 / 0.596; CTI-RCM-2021 0.656 / 0.518 / 0.573; fresh 2026 CVEs 0.506 / 0.358 / 0.392; non-security MMLU 0.524 /
0.396 / 0.650. Routing: R1 0.997 (met), R2 0.065 (not met). Files `block_l16_models.json`, `block_l16_mesh_check.json`,
`block_l16_mesh.json`.

## 6. Threats to validity (include these)

Small test sets in the early blocks; one small model family; weak "big" models; easy SMS corpus with a style gap; Banking77
grouping is ours; only six security intents across router folds; label noise is random and simulated; synthetic labels not
hand-verified; reward weights and cost units chosen by hand; single run per pre-registered experiment; one machine.

## 7. Agent Lightning / RL status (engineering notes, NOT a research result)

State as of 2026-11-29. Safe wording: "an RL router path was implemented and its training loop ran for three steps on toy
tasks; it shows the pipeline runs, not that the router learns, and no RL result exists."
- Mac, no GPU: agentlightning 1.0.3 server, controller and proxy ran our agent with a stub model; rewards matched.
- Kaggle T4, toy tasks: reached vLLM serving, agent rollouts and accepted reward posts, then ran out of GPU memory before
  the update. Required: verl 0.7.1, vllm 0.12.0, transformers 4.56.2, jax removed, a `libcuda` link, sdpa attention.
- Two integration bugs found and fixed there: wrapped task rows, and one env map shared by both reward modes.
- A further attempt on 2026-11-29 with `max_position_embeddings=1024` failed the same way (6.25 GiB asked, 1.99 GiB free,
  inside PyTorch's attention call; 96 successful event posts).
- Cause, found afterwards by reading the agentlightning 1.0.3 source: in its default mode every training row is padded to
  2,048 + 8,192 tokens whatever `data.*` says, which accounts for the 6.25 GiB and 25 GiB allocations. The project now sets
  those lengths from `data.*`.
- Re-run with that fix: three training steps completed (exit 0), but every reward was -1.0 and the gradient norm 0.0 (no
  route found in any reply; a four-message check suggested Qwen3's thinking mode).
- Re-run with thinking off: exit 0, mean reward 0.622 / 0.546 / 0.243 and gradient norm 1.43 / 0.38 / 0.0 over three steps
  on 48 toy tasks. Pipeline evidence only: no improvement was measured. Do not describe this as a trained router.

## 8. Related work to position against (verify each before citing)

Named in the project plan: NVIDIA's position paper on small language models for agents; ToolOrchestra / Orchestrator-8B;
Router-R1; R2-Reasoner; SciOrch; SWARM-LLM; G-Boost. The writer should also search for established LLM routing and cascade
work (for example FrugalGPT, RouteLLM) and contextual bandits (LinUCB). The Banking77 paper is Casanueva et al., 2020.
None of these bibliographic details were checked for this brief.

## 9. Open work before submission

1. Literature search and a clear statement of what is new (currently weak; strongest angle is the pre-registered negative results).
2. Hand-label `research/synth/review_100.csv` (`research/synth/review.py`), or drop the synthetic blocks from the paper.
3. Decide on stronger evidence: a stronger second-stage model, a second real shifted dataset, more seeds.
4. A router that also sees the small model's probability is a new design and needs its own pre-registration.
5. The repository is not published (no remote); an artifact-availability statement needs that decision first.
6. Author list, affiliations, venue and any AI-assistance disclosure the venue requires: the author must decide.

## 10. Reproduction and file map

- Log: `research/PLAN.md` (Appendix A). Short plan: `research/RESEARCH_PLAN.md` (its Agent Lightning notes predate section 7).
- Scripts: `research/*.py`; results: `research/results/`; data and manifests: `research/data/`.
- L5, L10, L11: `train_banking77_lora.py`; L6: `cascade_l6.py`; L7 to L9: `self_training_l7.py` to `l9.py`; L12, L13:
  `peft_agreement_l12.py`, `peft_diagnose_l13.py`; M1, M2: `router_headroom_m1.py`, `router_stage0_m2.py`, `router_stage1_m2.py`.
- Adapters, caches and the M2 outcome table are outside the repo in `~/slmesh-work/`.
- Tests: `pytest -q` (239 passed, 1 skipped on 2026-11-29).

---

# Appendix A: full experiment log (verbatim copy of research/PLAN.md)

# Research plan: learning to route a heterogeneous small-model mesh

Working title: *Learning to Route a Heterogeneous Small-Model Mesh from Implicit User Feedback*

## Question

Can a mesh of vendor-specialist small models (a tiny classifier, a security
model, a function-caller), coordinated by a router, match a single large model
on a safety task at a fraction of the cost? And does a router that *learns* from
user feedback stay good when the world or the mesh changes?

Task: consumer scam triage (is this message a scam?). Primary metric is the
**miss rate** (scams let through), because that is the harm to the user.

## Research questions

| RQ | Question | Experiment |
|---|---|---|
| RQ1 | Does a small-model mesh match a big model's accuracy at lower cost? | E1, E2 |
| RQ2 | Does a learned router beat a tuned rules cascade? | E1, E2 |
| RQ3 | How robust is router learning to noisy implicit feedback (undo, dismiss)? | E3 |
| RQ4 | Does a router trained before a change go stale when (a) a new scam style appears or (b) a node is swapped for a different version? Does online learning recover, and how fast? | E4 |
| RQ5 | Does an RL-trained LLM router (Agent Lightning) beat the bandit and the cascade? | E5 (closed, block M2: not answered; stage 2 not run) |

## Arms

- **B-small / B-sec / B-big**: one fixed judge (classifier, security model, big model).
- **Rules cascade**: classifier → security if unsure → big if still unsure. Thresholds swept in E2.
- **Learned (LinUCB)**: contextual bandit choosing among routes from cheap text features, updated online from one reward per request.
- **Learned (frozen)**: same, but learning stops at a cut-over point (E4) — the "shipped router" case.
- **RL router (closed 2026-11-25, block M2)**: a small LLM router trained with Agent Lightning on real harness rollouts. Not pursued after stages 0 and 1.

## Metrics

Miss rate (primary), false-alarm rate, accuracy, F1, cost units per request
(classifier 1, security 8, big 40, relative), escalation rate, p95 latency.
E4 adds: miss rate in phase B, in the first 25% of phase B (adaptation lag), and
on the novel scam style only.

## Protocol

- Seeds 42, 7, 99; mean ± std reported.
- Streams: the dataset shuffled and repeated for several epochs, so learned
  routers see each item more than once. Steady state = final third of the stream.
- Reward: +1 correct, 0 false alarm, −1 missed scam, minus 0.3 × cost/40.
- E3 flips the feedback label with probability p ∈ {0, 0.1, 0.2, 0.3}.
- E4: phase A (5 epochs, no novel scams) → phase B (4 epochs). Data drift adds
  the held-out "novel" scam category; node drift drops the classifier's skill
  (easy 0.92→0.85, hard 0.62→0.40) to model a silent model swap.

## Pilot results

Read these three blocks in order: real numbers first, then what the simulator says once
it is fed those real numbers, then the original (assumed-skill) pilot.

### A. Real models, E1 only (`results/real-e1`)

Qwen3-0.6B (Ollama, `think: false`) as classifier, Foundation-sec 1.1 8B Q4_K_M as security
model (llama.cpp), temperature 0. **No big model was configured**, so there is no B-big and
no escalation. Data: 91-item synthetic set, 75 non-novel items; 1 seed, 1 epoch, so each
number is one pass over 75 items (final third = 25 items). The learned arms barely get to
learn in one epoch. Treat differences below ~0.1 as noise.

| arm (all 75 items) | accuracy | miss rate | false-alarm rate | cost/req |
|---|---|---|---|---|
| B-small (Qwen3-0.6B) | 0.707 | 0.324 | 0.268 | 1.0 |
| B-sec (Foundation-sec) | 0.613 | 0.147 | 0.585 | 8.0 |
| Rules cascade (0.85/0.75) | 0.693 | 0.206 | 0.390 | 4.3 |
| Learned (LinUCB) | 0.680 | 0.176 | 0.415 | 5.6 |
| Post-class (LinUCB) | 0.733 | 0.235 | 0.293 | 2.2 |

Measured node skills (`results/real-e1/skills.md`): both models are perfect on easy items
(1.00, n=34) and weak on hard ones (classifier 0.46, security 0.29, n=41). Security is worse
than chance on hard items because it flags legitimate OTP/receipt messages. **Confidence is
nearly uninformative**: mean confidence 0.82 when right vs 0.78 when wrong (classifier) and
0.90 vs 0.90 (security); ECE 0.23 and 0.29. A confidence-threshold cascade therefore has
little to work with on these models.

Real vs simulated (assumed skills) on the same arms: the simulator promised the cascade would
reach about 0.95 accuracy and 0.03 miss; real small models reach 0.69 and 0.21. The sim-v0
conclusion "cascade ≈ big model at a third of the cost" is **not supported** for these two
models; it depended on assumed skills and on confidence being informative.

### B. Simulator fed with measured skills (`results/sim-v1`; like-for-like old skills: `results/sim-v1-assumed`)

Classifier and security skills and the confidence signal are the measured values (see the
calibration log above); the big model is **still assumed** (0.98 easy / 0.94 hard) and
dominates every result that uses it. Final-third numbers, mean ± std over 3 seeds:

| arm | sim-v1-assumed: miss @ cost | sim-v1 (measured): miss @ cost |
|---|---|---|
| B-small | 0.235 @ 1.3 | 0.289 @ 1.0 |
| B-sec | 0.103 @ 8.0 | 0.343 @ 8.0 |
| B-big | 0.025 @ 40 | 0.025 @ 40 |
| Rules cascade, small_conf=0.9 (E2) | 0.030 @ 13.3 | 0.277 @ 10.9 |
| Learned pre-router (LinUCB) | 0.059 @ 11.0 | 0.139 @ 23.5 |
| **Post-class (LinUCB)** | 0.066 @ 16.4 | 0.087 @ 24.2 |

### C. Does the post-classification router beat the tuned cascade (small_conf=0.9)?

The test was: lower miss rate at equal or lower cost. **No, in neither simulated world.**

- With assumed skills it is worse on both: 0.066 miss at 16.4 units vs the cascade's 0.030
  at 13.3 (std 0.021 and 0.005 respectively; the miss gap is within about 2 std, the cost gap is not).
- With measured skills its miss rate is much lower (0.087 vs 0.277), but it gets there by
  sending about 55% of requests to the big model (cost 24.2 vs 10.9). No cascade threshold
  reaches that miss rate at any cost up to 15.4, because confidence carries no signal, so the
  cascade cannot buy accuracy by spending more. That is a point about the cascade, not an
  efficiency win for the router: the benefit comes from the assumed big model, and plain
  B-big is still better (0.025 miss at 40). The pre-router reaches a similar place (0.139 ± 0.071,
  not distinguishable from 0.087 ± 0.015 at 3 seeds).
- In E4 (drift, measured skills) the post-class router also has lower miss than the cascade
  after the change, and freezing it costs little, but it spends about 3x more per request (23–27 vs 7–9 units), and the
  same big-model caveat applies.
- On real models (block A, no big model) the post-class router matched the best accuracy
  at the lowest cost (2.2 units), but with 1 epoch and 25 items in the final third that is a
  hint, not a result.

### E. Round 2: self-consistency confidence, a real escalation model, 3 seeds x 3 epochs

Runs: `results/real-conf` (confidence measurement), `results/real-e1-v2` (E1 + E2, k=5 confidence),
`results/real-e1-v2-greedy` (same, k=1 stated confidence), `results/sim-v2` (simulator with all
measured profiles). Escalation node: **local qwen2.5:7b-instruct** via Ollama, chosen because no cloud
key was supplied. Its card costs 8 units (same class as the 8B security model), so "cost" in these
runs is not the 40-unit big-model cost used in the simulator. In the k=5 run each judge call costs
k times more, which is why its cost columns are 5x higher.

**Caveats first.** Models run at temperature 0, so the 3 seeds only reshuffle the stream; the
cascade has std 0 and the effective sample is the 75 non-novel items (**34 scams**). One missed scam
is 0.029 of miss rate, so differences of 0.03-0.06 are one or two messages. E3 and the drift
experiments were not run on real models. The escalation model is a local 7B, not an accurate
cloud model.

**1. Self-consistency confidence did not give a usable signal (`real-conf/skills.md`).**
AUROC of confidence vs. correctness (0.5 = no signal):

| node | stated confidence (k=1) | self-consistency (k=5, T=0.7) |
|---|---|---|
| classify (Qwen3-0.6B) | 0.54 | 0.58 |
| security (Foundation-sec 1.1 8B) | 0.68 | 0.56 |
| escalate (Qwen2.5-7B), k=1 only | 0.61 | not measured |

With k=5, mean confidence was 0.97 when right and 0.93 when wrong (classifier) and 1.00 vs 0.96
(security): the models are consistently wrong, so agreement across samples does not flag the hard
items. ECE got slightly worse (0.234 to 0.297, 0.294 to 0.303). Accuracy by difficulty was unchanged.
I did not tune k or the temperature after seeing this.

**2. The big model is weak (`real-e1/skills.md`).** Qwen2.5-7B: easy 0.82 [0.67, 0.92], hard 0.44
[0.30, 0.59], novel 1.00 [0.81, 1.00]; scam recall 1.00 but benign specificity 0.29. It mostly
flags everything as a scam. `SimProfile` "big-generalist" now holds these numbers (old assumed:
0.98 / 0.94); `results/sim-v1*` predate this change.

**3. E1, all slices (mean over 3 seeds; miss = missed scams, FA = false alarms on benign):**

| arm | greedy (k=1): acc / miss / FA / cost | self-consistency (k=5): acc / miss / FA / cost |
|---|---|---|
| B-small | 0.707 / 0.324 / 0.268 / 1.0 | 0.707 / 0.324 / 0.268 / 5.0 |
| B-sec | 0.613 / 0.147 / 0.585 / 8.0 | 0.613 / 0.147 / 0.585 / 40 |
| B-big (Qwen2.5-7B) | 0.613 / 0.000 / 0.707 / 8.0 | 0.613 / 0.000 / 0.707 / 8.0 |
| Rules cascade (0.85/0.75) | 0.733 / 0.059 / 0.439 / 5.1 | 0.747 / 0.235 / 0.268 / 9.5 |
| Learned pre-router | 0.763 / 0.046 / 0.396 / 6.0 | 0.750 / 0.124 / 0.355 / 13.9 |
| Post-class | 0.748 / 0.059 / 0.412 / 5.7 | 0.785 / 0.075 / 0.331 / 12.1 |

B-big has zero misses only because it calls 71% of benign messages scams; miss rate must be read
with the false-alarm rate (an "always scam" rule also has zero misses).

**4. Answers.**

- **Does the cascade now beat B-small on miss rate?** With stated (greedy) confidence, yes:
  0.059 vs 0.324 (2 vs 11 of 34 scams) at 5.1 vs 1.0 cost units, but false alarms rise from 0.268
  to 0.439 and accuracy barely moves (0.733 vs 0.707). Where the gain comes from: the classifier
  often answers with confidence exactly 0.5 (33 of 91 items, about 36%; the other 58 are at 0.8 or above); those go to the security model, which catches most
  scams but also over-flags. So it is a confidence-gated hand-off that happens to work, not a
  calibrated one. With k=5 confidence the cascade is worse (miss 0.235, cost 9.5): consistent
  samples turn those 0.5s into 0.8-1.0, so almost nothing is escalated (2.7% vs 9.3%). Self-consistency
  removed the only signal the cascade was using.
- **Does post-class beat the cascade at equal or lower cost?** Not demonstrably. Greedy: same
  miss (0.059 vs 0.059), slightly fewer false alarms (0.412 vs 0.439), slightly higher cost
  (5.7 vs 5.1). In the final third post-class has 0.029 miss (1 of 34) at 5.6 vs the cascade's
  0.059 at 5.1: higher cost, one message of difference. The pre-router does as well or better
  (final third: 0.010 miss, 0.791 accuracy at 5.9). With k=5, post-class has far lower miss than the
  cascade (0.075 vs 0.235) but at higher cost (12.1 vs 9.5), so the equal-or-lower-cost condition fails
  there too.
- **E2 (threshold sweep, real):** with greedy confidence every threshold from 0.6 to 0.95 gives the
  same result (miss 0.059, cost about 5): the stated confidences are clustered at a few values, so
  thresholds do nothing. Only small_conf=1.01 (always consult security) differs, at higher cost and
  more false alarms.
- **Simulator vs. real.** `sim-v2` (all measured profiles) predicts a cascade miss of about 0.3 and
  no gain from escalation. The real greedy cascade reached 0.059. The simulator draws errors
  independently and symmetrically; real errors are correlated and biased toward "scam", so the
  simulator is not a good predictor of these arms. Treat sim results as pipeline checks only.

### F. Real SMS data (`results/real-sms-v0`; Mishra and Soni corpus, CC BY 4.0)

Data: `research/data/smishing_v0.jsonl`, 300 messages sampled from the corpus (120 scam = smishing,
180 benign = ham; the 489 "spam" messages dropped; provenance in `research/data/smishing_mishra_soni/README.md`).
Models and settings as in block E, greedy confidence, 3 seeds x 3 epochs, E1 + E2. One missed scam
is 0.008 of miss rate; one false alarm is 0.006.

**Caveats first.** (a) Temperature 0, so seeds only reshuffle the stream and change the learned
routers' exploration. (b) The ham reads like older conversational SMS and the scams are obvious
promotional/phishing text, so a model can separate them partly by style; treat accuracy as an upper
bound, not a deployment estimate. (c) Label noise exists (the first sampled "smishing" message is a
classic prize spam). (d) There is no held-out set: learned routers are scored on the final third of their
own online stream. (e) Nothing was tuned on this data, but the analysis was written after seeing it.
(f) The escalation model is the weak local 7B. (g) The mapping spam -> dropped is a judgment call.

**Node skills (`skills.md`; no easy/hard split exists for real data, so those cells are empty):**

| node | scam recall | benign specificity | ECE | AUROC (confidence vs. correct) | mean conf right / wrong |
|---|---|---|---|---|---|
| classify (Qwen3-0.6B) | 0.77 [0.68, 0.83] | 0.87 [0.82, 0.91] | 0.308 | **0.42** | 0.71 / 0.82 |
| security (Foundation-sec 1.1 8B) | 0.99 [0.95, 1.00] | 0.89 [0.84, 0.93] | 0.056 | 0.77 | 0.93 / 0.85 |
| escalate (Qwen2.5-7B) | 1.00 [0.97, 1.00] | 0.51 [0.43, 0.58] | 0.216 | 0.64 | 0.87 / 0.84 |

The security model is much better here than on the synthetic set (overall about 0.93 accuracy vs
0.29 on the synthetic hard items) and its confidence is usable (AUROC 0.77, ECE 0.056). The likely
reason is that the synthetic hard items are adversarial look-alikes (legitimate OTP and receipt
messages) that this corpus mostly lacks; that explanation is not tested. The classifier is more confident when it is wrong
(AUROC 0.42, below chance).

**E1 (all slices; mean over 3 seeds):**

| arm | accuracy | miss | false alarm | cost |
|---|---|---|---|---|
| B-small | 0.830 | 0.233 | 0.128 | 1.0 |
| **B-sec** | **0.933** | **0.008** | 0.106 | 8.0 |
| B-big (Qwen2.5-7B) | 0.703 | 0.000 | 0.494 | 8.0 |
| Rules cascade | 0.810 | 0.117 | 0.239 | 6.2 |
| Learned pre-router | 0.917 | 0.025 | 0.121 | 6.5 |
| Post-class | 0.912 | 0.025 | 0.130 | 5.0 |

**Answers on this data.**

- **Does the cascade beat B-small on miss rate?** Yes (0.117 vs 0.233, 14 vs 28 of 120 scams), but
  accuracy is lower (0.810 vs 0.830) and false alarms nearly double (0.239 vs 0.128), at 6x the cost.
  The cause is the weak escalation model overriding the security model's verdict whenever security
  confidence is under 0.75 (13% of messages).
- **Does post-class beat the cascade at equal or lower cost?** Yes, on this data: miss 0.025 vs 0.117,
  false alarms 0.130 vs 0.239, accuracy 0.912 vs 0.810, at lower cost (5.0 vs 6.2). It escalates more
  often (33% vs 13%) but avoids the classifier-then-security double call. The pre-router does about
  as well (0.917 / 0.025 / 0.121 at 6.5). Seed std is one scam (miss +/- 0.005).
- **But neither beats just calling the security model.** B-sec has the best accuracy (0.933) and
  lowest miss (0.008) of every arm at cost 8.0. Post-class is 37% cheaper (5.0) and gives up about
  0.02 accuracy and two missed scams in 120. So the router's value here is cost, not quality, and it
  depends on a small model of unknown quality being in the pool.
- **E2:** thresholds 0.6 to 0.95 all give the same result (the classifier's confidences carry no
  signal, AUROC 0.42). Only small_conf = 1.01 (always consult security) changes anything: miss 0.025,
  false alarms 0.222, cost 10.1, still worse than B-sec because of the escalation override.

**Comparison with block E.** The qualitative picture agrees on one point and not on another. Agrees: the
classifier's confidence is useless and confidence thresholds do nothing. Differs: on the synthetic hard
items no router reached a good operating point and B-sec was poor; on this data B-sec is the best arm
and a learned router can match most of it for less. Which regime real traffic is in is the open question.

### G. Held-out test, TF-IDF baseline, security-gated cascade (`results/real-sms-v1`)

**Caveats first.**
- Test set is n=120 (48 scam, 72 benign). One missed scam moves miss rate by 0.021; one
  false alarm moves false-alarm rate by 0.014. Differences of one or two items are noise.
- 12/120 test messages have a near-duplicate (Jaccard >= 0.8) in train. This helps the
  TF-IDF model most and is not removed from the numbers.
- Models run at temperature 0, so the three seeds change only the learned routers'
  exploration; the fixed arms have std 0.000 because they are identical runs, not
  because they are precise estimates.
- Label noise (prize spam labelled smishing) and a style gap between ham and smishing
  remain; the real data has no easy/hard labels.
- Nothing was tuned on test. Learned routers trained online on train (3 epochs), then
  froze. TF-IDF LR (C=1000 by CV; the data is nearly separable) saw train only.
- The escalation model (Qwen2.5-7B) is weak on this task: B-big has 0.47 false-alarm rate.
- The security adapter reads the first-stage verdict as a hint. So "gated esc_below=0.0"
  (hinted by Qwen3) scores 0.900 / miss 0.062, below B-sec (no first stage) at
  0.942 / 0.021. A wrong first stage drags security down; the arms are not equivalent.

**Held-out E1 (test; cost units: Qwen3 1.0, security 8, escalate 8, LR 0.05)**

| arm | acc | miss | false alarm | cost |
|---|---|---|---|---|
| B-small (Qwen3) | 0.842 | 0.250 | 0.097 | 1.0 |
| B-sec | 0.942 | 0.021 | 0.083 | 8.0 |
| B-lr (TF-IDF LR) | 0.942 | 0.062 | 0.056 | 0.1 |
| Rules cascade | 0.792 | 0.188 | 0.222 | 6.1 |
| Learned LinUCB | 0.919 | 0.035 | 0.111 | 8.0 |
| Post-class LinUCB | 0.906 | 0.042 | 0.130 | 7.9 |
| Rules cascade [lr first] | 0.975 | 0.000 | 0.042 | 1.7 |
| Learned LinUCB [lr first] | 0.961 | 0.028 | 0.046 | 1.2 |

**E2 (test).** Gated route with Qwen3 first: 0.850-0.900 at cost 9-17, never above B-sec.
Threshold had almost no effect because the weak escalation model rarely beats security's
confidence. With LR first, the gate gives 0.958 / miss 0 at cost 8.2-8.7 (esc_below
0.7-0.8), against B-sec 0.942 at 8.0: the gain is the LR hint, not the gate, and the cost is
the same as B-sec. LR-first cascade at small_conf 0.85 gives 0.975 / miss 0 / cost 1.7.

**Findings.**
1. A non-LLM TF-IDF model matches B-sec accuracy (0.942) at about 1/80 of the cost, with
   a higher miss rate (0.062 vs 0.021, i.e. 3 vs 1 scams of 48; intervals overlap).
2. Beats B-sec on accuracy and miss at lower cost: yes, one arm. LR-first rules cascade
   (small_conf 0.85): 0.975 vs 0.942, miss 0.000 vs 0.021, cost 1.7 vs 8.0. The accuracy
   gap is 4 items out of 120; read it as "at least as good at a fifth of the cost", not as
   proven better.
3. The security-gated cascade does not help with Qwen3 first. The original plain cascade
   with Qwen3 first is the worst arm (0.792).
4. Learned routers did not beat the simple LR-first cascade. LinUCB [lr first] had miss
   0.028 +- 0.026 at cost 1.2.
5. Why LR works as a gate: ECE 0.063, AUROC 0.98, 100% accurate at confidence >= 0.9
   (n=94). Qwen3 AUROC is 0.36, so its confidence cannot gate anything.

**Not shown.** Results on a dataset without the style gap; a held-out set with
duplicates removed; whether the LR advantage survives a different corpus.

### H. Online learning for the tfidf-lr node (`results/real-sms-v1/online_tfidf`)

**Superseded result.** The first version of this block (guard of 30 messages, accuracy and
scam recall, tol 0.01) said guarded feedback beat the static model (0.925 vs 0.887). That
guard flipped on a single message and did not meet the shared Guard's rules (>= 100 items,
log-loss plus per-class recall, tol >= 1/n). The numbers below replace it; the old ones are
in git history only.

**Caveats first.** Test n=120 (48 scam); 5 shuffles of a 180-message train split. The
"deployed" model starts from 30 messages (vocabulary fixed from them), the guard takes 100
of the remaining 150, and the stream is only 50 messages: 5 batches of 10. Learning rate
0.5, batch 10, tol 0.01 were set before the run and not changed after seeing results. Label
flips are random, not adversarial. Labels are the dataset's own; no real feedback stream
exists.

| stream labels | arm | accuracy | scam recall | specificity | batches accepted/rejected |
|---|---|---|---|---|---|
| clean | static (30-msg model) | 0.862 | 0.717 | 0.958 | - |
| clean | online guarded | 0.862 | 0.717 | 0.958 | 0.2 / 4.8 |
| clean | online unguarded | 0.842 | 0.654 | 0.967 | 5.0 / 0.0 |
| clean | full retrain (reference) | 0.927 | 0.838 | 0.986 | - |
| 20% flipped | static | 0.862 | 0.717 | 0.958 | - |
| 20% flipped | online guarded | 0.867 | 0.737 | 0.953 | 0.6 / 4.4 |
| 20% flipped | online unguarded | 0.830 | 0.842 | 0.822 | 5.0 / 0.0 |
| 20% flipped | full retrain (reference) | 0.840 | 0.700 | 0.933 | - |

**Findings.**
1. With the strict guard, online updates almost never pass (about 1 batch in 25), so the
   guarded model is the static model. The guard did its protective job under flipped
   labels (unguarded specificity 0.82, guarded 0.95) but it also blocked clean learning.
2. Online SGD from 50 single-pass messages did not help even without the guard on clean
   labels (0.842 vs 0.862). We have no evidence from this run that online updates to
   tfidf-lr improve it at this data volume.
3. Full retraining from seed + stream (which can add vocabulary) is the only arm that
   improved on clean labels (0.927). Retraining on a schedule, gated by the guard, looks
   more promising than per-batch SGD; not tested here.
4. Untested: larger streams, smaller learning rates, or a looser tol. Choosing these now,
   after seeing this result, would be tuning on test; if tried, pick them on a held-out
   slice of train and say so.

### I. LoRA fine-tuned Qwen3-0.6B vs TF-IDF-LR (`results/real-sms-v1/lora`)

**Caveats first.**
- One run. Hyperparameters (3 epochs, batch 4, 8 layers, lr 1e-4, val 15%) were fixed in
  `research/mesh.sms.tune.yaml` before training; nothing was re-run or adjusted after seeing results.
- Test n=120 (48 scam). A perfect score has a 95% lower bound of 0.969, and a ceiling hides
  differences: test cannot rank LoRA above 1.000. The 100-message guard (below) is a second,
  independent estimate; it was also used to accept the candidate, so it is slightly optimistic for
  LoRA (one candidate only).
- The dataset is easy: smishing and ham differ in style, and labels are noisy in places. TF-IDF
  reaching 0.94 shows the same. Do not read this as a general result for scam detection.
- Training used 165 of the 180 train messages: 15 were dropped as near-duplicates (Jaccard >= 0.8)
  of test or guard texts. TF-IDF-LR was trained on all 180, including about 12 near-duplicates of
  test, so if anything TF-IDF had the advantage. 12 test messages sit at Jaccard 0.5-0.8 of a LoRA
  training text; results on the 108 with none above 0.5 are the same.
- LoRA is a 0.6B LLM call (card cost 1.0; earlier B-small p95 was about 200 ms); TF-IDF-LR is
  cost 0.05. LoRA does not win on cost against TF-IDF, only on accuracy.
- The trained completion always says `"confidence": 1.0`, so the node's self-reported confidence is
  useless for gating. The probability read from the label logits is calibrated (test ECE 0.005),
  but only the MLX scorer produces it; whether Ollama exposes logprobs was not checked. No cascade
  with LoRA as first stage was run.

**Test split (n=120)**

| arm | accuracy [95% CI] | miss | false alarm | log-loss | ROC-AUC |
|---|---|---|---|---|---|
| LoRA-Qwen3-0.6B | 1.000 [0.969, 1.0] | 0.000 | 0.000 | 0.006 | 1.000 |
| base Qwen3-0.6B (same logit probability) | 0.825 [0.747, 0.883] | 0.208 | 0.153 | 0.615 | 0.882 |
| TF-IDF-LR | 0.942 [0.884, 0.971] | 0.062 | 0.056 | 0.112 | 0.994 |
| B-sec (block G, cost 8) | 0.942 | 0.021 | 0.083 | - | - |

Low-overlap subset (n=108): LoRA 1.000, base 0.815, TF-IDF-LR 0.935.
Guard set (n=100, fresh corpus rows, not trained on): LoRA 0.970 (scam recall 0.975, benign
recall 0.967, log-loss 0.118); TF-IDF-LR 0.930 (miss 0.125, false alarm 0.033, log-loss 0.147);
base 0.780 (log-loss 0.622).

**Pipeline check (real model, end to end).** 165 labelled messages -> `slmesh tune run`: 100 s on
the M-series Mac -> guard accepted (log-loss 0.622 -> 0.118) -> `mlx_lm.fuse` -> `ollama create`
from the fused safetensors (2 s, 1.2 GB) -> Ollama greedy verdicts agree with the MLX decision on
100/100 guard messages, 0 parse failures (`research/check_ollama_lora.py`).
Findings on serving: `mlx_lm.fuse --export-gguf` refuses Qwen3 ("not supported"); Ollama imports
the fused HF safetensors directly, so GGUF conversion was not needed. `llama-server --lora` was not
tried (needs a GGUF adapter and llama.cpp's converter, which is not installed).

**Findings.**
1. The tuning loop works on a real model within a laptop budget, and the guard made the accept
   decision (a clear improvement over the untuned model on every guard metric).
2. LoRA-Qwen3 beats base Qwen3 by a wide margin and is ahead of TF-IDF-LR on both test (1.000 vs
   0.942, 7 messages) and guard (0.970 vs 0.930, 4 messages). The direction is consistent; the counts
   are small and the guard intervals overlap.
3. Against B-sec on test: LoRA matches or beats it on accuracy and miss at about 1/8 of the cost
   (cost 1 vs 8), on this easy dataset.
4. Not shown: LoRA on a harder dataset, LoRA as a cascade first stage (needs a usable confidence
   at serving time), llama.cpp adapter loading, and whether gains hold as labels arrive over time.

### J. Plan: LoRA-Qwen3 as the cascade's first stage (not run yet)

**What the logprob check found** (`research/check_ollama_logprobs.py`, guard set, n=100; Ollama
0.40.16). Both `/api/chat` and the OpenAI-style endpoint return logprobs with `top_logprobs`. The
model emits its trained `<think></think>` block, then `{"label": "`, so p(scam) is read from the
token after `"label": "`. Against the MLX logit probability: mean absolute difference 0.0007,
max 0.030, decisions identical (100/100). Confidence from it: accuracy 0.97, ECE 0.029, AUROC of
confidence vs correctness 0.942; only 4 of 100 messages have confidence below 0.9. So the serving
path gives a usable confidence, but few items fall in the uncertain band: gating will move little
traffic, and measuring it needs more data than test provides.

**The design problem.** LoRA scored 1.000 on test, so on test no cascade can beat it on accuracy;
test can only show cost. Any claim about a LoRA-first cascade needs data where LoRA makes errors.
Plan: build two fresh sets from corpus rows not in train, test or guard (near-duplicate filtered
at Jaccard 0.8, also against each other): `dev` (n=200: 70 scam / 130 benign) for choosing the
cascade threshold, and `eval2` (n=600: 200 scam / 400 benign), read once. At the guard's 3% error
rate, eval2 yields about 18 errors per arm, enough to see differences of about 3 points. Still the
same easy corpus; this plan does not test a harder distribution.

**Steps, each with tests and a commit**
A. (DONE, tests in tests/test_logprobs.py) Tool: Ollama backend returns logprobs when a node sets `confidence: logprobs`; the node
   replaces the parsed confidence with max(p, 1-p) from the label token (as `samples` already
   overrides it). Fixture of a real Ollama response in tests/fixtures. New card
   `qwen3-0.6b-sms-lora` (cost 1.0, same as base). Research mesh `mesh.sms.lora.yaml`.
B. (DONE) Research: `make_eval_sets.py` writes dev and eval2 (seeded, filtered, hashes recorded).
   The corpus repeats scam templates: after dropping near-duplicates of train/test/guard and of
   each other only 259 fresh scam messages exist (638 in the corpus), 11 short of the 270 planned.
   The 0.8 rule was kept. Sizes used: eval2 600 (200 scam / 400 benign, as planned, sha b3fe9082c7efeb6c);
   dev 200 (59 scam / 141 benign, sha ce6659bb80165ac1). Dev has few scams: a threshold chosen on
   about 59 scams, with the LoRA model making roughly 1-2 errors there, is close to noise, so in step C
   the thresholds follow a rule fixed in advance (below) and dev is used only to check cost.
   `--check` verifies all five sets are disjoint (exact and Jaccard >= 0.8); it passes.
C. Fix before looking at eval2: arms and thresholds. Arms: B-lora, B-lr, B-sec, LoRA-first rules
   cascade (small_conf swept on **dev only** over {0.6,0.7,0.8,0.85,0.9,0.95,1.01}), LoRA-first
   gated route (esc_below swept on dev), LR-first cascade at 0.85 (the block G best). Pick each
   threshold on dev by the rule: the lowest cost at which dev miss rate is no higher than the
   always-escalate setting's; ties go to the higher threshold. eval2 is then run once with those.
D. (not built; see block K) Optional, only if A-C show LoRA and TF-IDF err on different messages: a chain route
   (LR -> LoRA -> security) with per-node thresholds. Not started; needs a generalised cascade.
E. Report as block K: caveats first, miss and false-alarm with Wilson intervals, cost, escalation
   rate; say plainly if the cascade does not beat B-lora.

**Step A result, expectation check (guard set, through the real mesh node, n=100).** All 100 calls
returned `confidence_source: logprobs`; accuracy 0.97. The 3 errors have confidence 0.99, 0.80 and
0.98, so a confidence gate at 0.9 would send only one of the three to the next stage; the other two
are confidently wrong. Expect the LoRA-first cascade to recover little beyond B-lora, and to be
useful mainly if the next stage is right on exactly those messages. This is 3 errors: treat it as a
reason to size eval2 for a null result, not as a finding.

**Compute and risk.** All local, no paid API. B-sec on 800 messages is the long pole (about an hour
or more at the observed 6-12 s per message; cache it). Disk is at 8.7 GB free; caches are small.
Win condition fixed in advance: a cascade counts as better than B-lora only if its miss rate is no
higher and its cost is lower, or its miss rate is lower by more than one standard error. Otherwise
the answer is that the LoRA model alone is the better arm on this corpus.

### K. LoRA-first cascade study (`results/real-sms-v1/cascade`)

**Caveats first.**
- Protocol fixed before any run (block J): thresholds chosen on dev by a rule written in advance,
  eval2 read once (the script refuses a second run). Nothing was re-run after seeing results.
- Same easy corpus as before (smishing vs ham, style gap, some label noise). eval2 has 200 scam /
  400 benign, so one missed scam moves miss rate by 0.005 and one false alarm by 0.0025. A 95%
  upper bound on the LoRA model's miss rate is 2.8%, not zero.
- The dev set has only 59 scams (the corpus ran out of fresh scam templates, block J step B), and
  the LoRA model made 0 errors on it. The threshold rule therefore picked 0.6 for both families,
  the lowest-cost candidate, which effectively disables escalation. That is what the rule says; it
  is not evidence that 0.6 is a good threshold.
- Cost units are relative (Qwen3/LoRA 1, security 8, escalate 8, TF-IDF 0.05). Latency is from one
  M-series Mac with models at temperature 0.
- Security reads the first stage's verdict as a hint (block G), so the LoRA-first arms are not
  independent of the first stage.

**eval2 (n=600, 200 scam)**

| arm | accuracy | miss [95% CI] | false alarm [95% CI] | errors | cost | sec rate | p95 ms |
|---|---|---|---|---|---|---|---|
| B-lora | 0.983 | 0.005 [0.001, 0.028] | 0.022 [0.012, 0.042] | 10 | 1.00 | 0.00 | 255 |
| B-lr | 0.950 | 0.090 [0.058, 0.138] | 0.030 [0.017, 0.052] | 30 | 0.05 | 0.00 | 0 |
| B-sec | 0.882 | 0.015 [0.005, 0.043] | 0.170 [0.136, 0.210] | 71 | 8.00 | 1.00 | 10850 |
| LR-first cascade @0.85 | 0.957 | 0.035 [0.017, 0.070] | 0.048 [0.031, 0.073] | 26 | 1.36 | 0.13 | 3350 |
| LoRA-first cascade @0.6 | 0.982 | 0.005 [0.001, 0.028] | 0.025 [0.014, 0.045] | 11 | 1.04 | 0.00 | 255 |
| LoRA-first gated @0.6 | 0.967 | 0.000 [0.000, 0.019] | 0.050 [0.033, 0.076] | 20 | 9.01 | 1.00 | 3234 |

Dev (n=200, 59 scam): B-lora 0 errors; B-lr 11; B-sec 26; LoRA-first cascade 1 to 4 errors across
thresholds; the always-escalate settings (1.01) added false alarms (4 errors).

Errors against B-lora on eval2: the LoRA-first cascade fixes 0 of its errors and adds 1; the gated
route fixes 1 and adds 11; B-lr fixes 8 and adds 28; B-sec fixes 2 and adds 63. B-lora's 10 errors
are 9 false alarms and 1 miss.

**Findings.**
1. Against the win condition fixed in block J, no cascade beats the LoRA model alone. The cascade
   at 0.6 has the same miss rate at higher cost. The gated route has miss 0.000 vs 0.005 (one scam
   of 200, within one standard error of 0.005) at 9 times the cost and 2.3 times the false alarms.
2. On this corpus the fine-tuned 0.6B model is the best arm: 0.983 accuracy at cost 1, ahead of the
   TF-IDF baseline (0.950 at cost 0.05), the 8B security model (0.882 at cost 8) and every cascade
   built from them. Confidence gating did little: block I's guard data already showed most of the
   LoRA model's errors were confidently wrong.
3. The 8B security model is the weak link here: it flags 17% of benign messages as scams, so
   anything that routes through it adds false alarms. Escalation helps only if the next stage is
   better than the first, and on this data it is not.
4. TF-IDF is the better choice when cost dominates (0.05 vs 1.0, accuracy 0.950 vs 0.983).

**Not shown.** A harder distribution than this corpus; a stronger second stage (the security and
escalation models were used as they are, with prompts not tuned for this task); whether the gap
survives drift; and a TF-IDF -> LoRA chain (plan step D, not built). The two models do err on mostly
different messages on eval2 (TF-IDF is right on 8 of LoRA's 10 errors; LoRA is right on 28 of
TF-IDF's 30), which was step D's condition. Whether a chain can use that is untested: it needs the
cheap model's confidence to flag exactly the messages LoRA gets wrong, and the TF-IDF-first
cascade, which sends uncertain messages to the 8B model instead, fixed 8 of LoRA's errors but added 24.

### D. Earlier simulated pilot (`results/sim-v0`, assumed skills, kept for the record)

Superseded by block B: sim-v0 cannot be reproduced exactly after the parser change in the
calibration log, and its assumed skills were wrong for the classifier (hard) and security.

**Caveat for the sim-v0 list below:** these come from the simulated backend with *assumed* model skills
and a 91-item synthetic dataset. They validate the pipeline and suggest
hypotheses; they are not evidence about real models.

Std across seeds is large relative to some gaps.

1. **Cascade ≈ big model at about a third of the cost.** With
   small_conf = 0.9, the cascade reached 0.957 accuracy and a 0.034 miss rate
   at 13.5 cost units per request, versus 0.954 and 0.046 at 40 units for B-big (E2/E1).
2. **The bandit pre-router does not beat a tuned cascade.** In steady state it
   sits above the cascade frontier (miss 0.074 at 12.1 units in E2; 0.039 miss
   but 0.110 false alarms in E1). Likely reason: it routes *before* seeing the
   classifier's confidence, using weak text features. → Next: a
   post-classification router that learns the escalation policy.
3. **Feedback noise hurts quickly.** Miss rate roughly 0.04 at p=0 and 0.11 at p=0.2 (E3).
4. **Frozen routers go stale.** On novel scams in phase B: frozen 0.318 miss,
   online 0.255, rules 0.198, B-sec 0.349, B-big 0.089 (E4-data). Online
   learning helps but lags; the confidence-driven cascade adapts best because it
   reacts per request. Under node drift the same ordering holds, with smaller gaps.

## Skill calibration log (SimProfile defaults)

Measured 2026-11-04 on real models by `research/measure_skills.py` (output:
`results/real-e1/skills.md`, `skills.json`). 91-item synthetic set, temperature 0, one
call per item; intervals are Wilson 95% and wide at this n.

| node | field | assumed (sim-v0) | measured | 95% interval |
|---|---|---|---|---|
| classify (qwen3:0.6b) | easy skill | 0.92 | 1.00 | 0.90–1.00 (n=34) |
| classify | hard skill | 0.62 | 0.46 | 0.32–0.61 (n=41) |
| classify | novel skill | 0.35 | 0.50 | 0.28–0.72 (n=16) |
| classify | confidence signal | informative | ~none (mean conf 0.82 right vs 0.78 wrong; ECE 0.23) | |
| security (foundation-sec 1.1 8B Q4) | easy skill | 0.96 | 1.00 | 0.90–1.00 (n=34) |
| security | hard skill | 0.86 | 0.29 | 0.18–0.45 (n=41) |
| security | novel skill | 0.62 | 0.94 | 0.72–0.99 (n=16) |
| security | confidence signal | informative | none (mean conf 0.90 right and wrong; ECE 0.29) | |
| escalate (big model) | all | 0.98 / 0.94 | **not measured** (no big model configured) | |

Changes: `SimProfile` defaults now hold the measured classifier and security skills, plus a
new `conf_signal` field (1.0 = confidence separates right from wrong, as assumed before;
0.1 for the classifier and 0.0 for security as measured). The old values live on as
`ASSUMED_PROFILES`; `research/run.py --profiles assumed` uses them.

Known gaps: the simulator's errors are symmetric, but the real security model mostly
false-alarms (scam recall 0.88, benign specificity 0.41) and the classifier misses more
(0.62 / 0.73). The big model is still an assumption.

**sim-v0 can no longer be reproduced bit for bit.** Step 3 made unparseable judge output
fail the step (so the cascade falls through) instead of silently becoming "benign"; the
simulator's 2–4% malformed replies are affected. Use `sim-v1-assumed` as the like-for-like
baseline.

## Next steps

1. **Real backends:** E1 and skill measurement are done for the classifier and security model
   (block A). Still missing: a real big model (the escalate node), more epochs and seeds with a
   non-deterministic setting, and E2–E4 on real models.
2. **Real data** (candidates, licenses checked on the dataset pages 2026-11-08; none downloaded):
   - **[downloaded and used in block F]** *SMS Phishing Dataset for ML and Pattern Recognition* (Mishra and Soni, Mendeley Data,
     doi 10.17632/f45bkkt8pr.1): 5,971 SMS (4,844 ham, 489 spam, 638 smishing), **CC BY 4.0**.
     Closest to this task; small download.
   - *UCI SMS Spam Collection* (Almeida and Hidalgo, 2011): 5,574 SMS ham/spam, **CC BY 4.0**.
     Standard benchmark, but "spam" is mostly promotions, not scams.
   - *Balanced Dataset for Spam and Smishing Detection using LLMs* (Mendeley Data,
     vmg875v4xs): 10,191 messages, 3,397 each of ham/spam/smishing, **CC BY 4.0**; language not
     stated on the page, so check before use.
   - Email alternative: MeAJOR corpus (arXiv 2507.17978; 135,894 emails from Nazario, Nigerian
     Fraud and TREC-05/06/07). The arXiv page shows CC BY 4.0, but that appears to be the paper's
     license; the dataset's own license and hosting were not stated. Do not use until confirmed.
3. ~~Post-classification learned router~~ built (`slmesh/planner/post.py`); evaluated in block C.
4. **Calibration:** measured twice (blocks A and E). Stated confidence is near-uninformative
   (AUROC 0.54 / 0.68), self-consistency is no better (0.58 / 0.56). Untried: token log-probs, a
   verifier prompt, or learning the escalation policy from the classifier's discrete outputs.
5. **E5 — RL router via Agent Lightning:** route a small LLM router's calls
   through the AGL proxy, train on real-harness rollouts with this reward.
6. **Drift + versioning:** test whether `slmesh.lock` mismatches predict router
   staleness (links to the Stale Facts work).

## Tuning plan (fine-tuning as a tool feature)

Built (step 1, tested with a fake trainer, no ML deps): shared Guard (`learn/guard.py`),
LabelStore (explicit labels only), `export_sft` (uses the node's adapter prompt; drops
guard/test near-duplicates at Jaccard >= 0.8; feedback never enters the guard), Tuner with a
versioned registry, and `slmesh.lock` entries recording base model, adapter, training-data,
guard-set and artifact hashes. Implicit signals are reserved for the Agent Lightning trainer.

Next:
- Step 2: `slmesh tune <node>` command over the pipeline.
- Step 3 (done, block I): mlx-lm LoRA trainer on the user's Mac (optional extra). First check how the adapter
  is served: Ollama and llama.cpp adapter loading, or fuse to GGUF. Confirm download/install
  sizes with the user first. Evaluation must compare LoRA-Qwen3 against TF-IDF-LR (B-lr:
  0.942 acc, 0.062 miss on test) as well as base Qwen3, with the guard set and test set kept
  out of training.
- Step 3 environment check (2026-11-18, nothing downloaded or installed): Apple silicon, 32 GB RAM,
  Metal GPU visible to MLX. mlx_lm 0.31.3 is installed in Homebrew's python3.11, not in `.venv`
  (torch/transformers also there). Disk is the tight resource: 12 GB free (99% used). Ollama
  0.40.16 and llama-server build 11960 are present; `llama-server --lora` exists but needs a GGUF
  adapter and the llama.cpp converter scripts are not installed. `mlx_lm.fuse --export-gguf`
  exists (Qwen3 support unverified). `mlx_lm.server --adapter-path` serves base + adapter
  directly, OpenAI-compatible, with no conversion. Training base: mlx-community/Qwen3-0.6B-bf16
  (Apache-2.0, 1.2 GB; the Ollama qwen3:0.6b blob is quantised and cannot be trained).
  Plan: evaluate with the MLX adapter first (read p(scam) from the label-token logits, which also
  gives a real confidence); only then test deployment through Ollama import, `--export-gguf`, or
  llama.cpp's converter. The trainer runs MLX in a subprocess of a configurable interpreter, so
  the tool never imports mlx.
- Step 4: Agent Lightning trainer (reward-based, uses the implicit signals), after its 1.0
  API is checked.

## Threats to validity

Synthetic, template-based data; simulated skills; small sample; reward weights
chosen by hand; cost units are relative, not measured energy or dollars.

## Related work to position against

NVIDIA's SLM-agents position paper (heterogeneous systems), ToolOrchestra /
Orchestrator-8B (RL-trained orchestrator), Router-R1 (multi-round RL routing,
descriptor-based generalisation), R2-Reasoner, SciOrch, SWARM-LLM (edge SLM
swarms), G-Boost (edge–cloud collaboration). Gap: real vendor specialists,
learning from implicit user feedback through the production harness, and
router staleness under drift.

## Block L: second-domain data (SAM + finance synthetic; Banking77 real)

**Everything under `research/synth/` and `research/data/synth_*` is SYNTHETIC.** Facts are invented,
labels come from explicit rules, text is written by a language model. High scores on it show that a
model learned invented rules, not real-world performance. Banking77 is the only real data here.

### Synthetic SAM-flavoured and finance sets (`synth_sam_v1`, `synth_fin_v1`)
- Pipeline: facts (`facts.py`) → label by rule (family tag = rule that fired) → render text with
  `llama3.1:8b` via local Ollama (`render.py`), a model NOT in any evaluated set. Mechanical checks
  reject texts that drop or leak a fact, add a dollar figure, or state a verdict ("matches", "exceeds").
- Labels: allow / deny / review. SAM: approve/deny/needs review. Finance: legit/fraud/needs review.
  About 10% are ambiguous "missing information" items (SAM 11.3%, finance 9.2%).
- Splits by rule family, not random. Held-out families (appear only in `test_heldout`):
  SAM `S_export`, `S_admin_tool`, `S_ok/renewal`; finance `F_exec_urgent`, `F_new_vendor_large`,
  `F_ok/recurring`. Train/held-out family overlap is empty; no exact-text duplicates.
- Sizes kept (SAM / finance): train 241 / 185, guard 131 / 115, dev 58 / 52, test_heldout 95 / 83,
  stream 145 / 109. Out of 1,400 generated items about 186 were dropped after 8 render tries.
- Drift knob (phase-B stream only): SAM auto-approve limit falls from 10 to 5 seats (6 to 10 seat
  requests flip allow → review); finance gains a reply-to-domain fraud pattern (`F_replyto`). A
  phase-A labeller calls `F_replyto` items legitimate; that is the drift.
- Provenance: seed 20261120; generator/render/build file hashes, renderer model digest, prompt hash
  and per-file sha256 are in `research/data/synth_v1_manifest.json`.
- 100 items for hand review: `research/synth/review_100.csv` (text, blank `your_label`) with answers
  in `review_100_key.csv`. **Do not train until the labels have been hand-checked.**
- Caveats: checks catch dropped or leaked facts but not a fact written wrongly (hence the review).
  The generator and renderer were revised after reading sample texts and before any model was trained
  or scored on it (data QA, not an outcome-based re-run). Drops were uneven across families (hard
  families such as bank-unverified and reply-to lose more), so they are slightly under-represented.
  Render cache lives in `~/slmesh-work/` because iCloud evicted it from the project folder.
- Gaps: Guard and the MLX trainer are binary; the three-way labels need a mapping before training.

### Banking77 (REAL data, CC BY 4.0; `research/make_banking77.py`)
- License checked on the Hugging Face card and the GitHub LICENSE: CC BY 4.0. 10,003 train and
  3,080 test queries, 77 intents.
- Multiclass: 8,501 train / 1,498 val / 3,079 official test (needs a multi-class scorer).
- Binary "security" view (grouping is OUR judgment, not part of Banking77): 8,400 train, 100 guard,
  2,799 test, 1,236 held-out-intent rows. Seven held-out intents never appear in train.

### Block L baseline: TF-IDF + logistic regression (`research/baseline_tfidf_l.py`, results in `research/results/block_l_tfidf_baseline.json`)
Trained on train only, scored once; no choices made on test. Synthetic rows are SYNTHETIC; Banking77 rows are REAL.
The synthetic review file was not hand-labelled by the user (all 100 `your_label` cells blank), so the
synthetic labels are rule-assigned and NOT hand-verified.
| set | split | n | acc | macro-F1 |
|---|---|---|---|---|
| SYNTHETIC SAM (3-way) | dev | 58 | 0.603 | 0.534 |
| | held-out families | 95 | 0.432 | 0.337 |
| | stream phase A | 46 | 0.543 | 0.541 |
| | stream phase B | 99 | 0.374 | 0.376 |
| | phase-B drift items only | 32 | 0.094 | 0.057 |
| SYNTHETIC finance (3-way) | dev | 52 | 0.654 | 0.580 |
| | held-out families | 83 | 0.193 | 0.133 |
| | stream phase A / B | 40 / 69 | 0.650 / 0.493 | 0.543 / 0.421 |
| | phase-B drift items only | 29 | 0.448 | 0.310 |
| REAL Banking77 security (binary) | test | 2,799 | 0.986 | 0.931 |
| | held-out intents | 1,236 | 0.803 | 0.685 |
| REAL Banking77 (77 intents) | official test | 3,079 | 0.888 | 0.888 |
Reading: a bag-of-words model does poorly on the synthetic rule tasks (they depend on numeric
and cross-field relations), collapses on unseen families and on the SAM policy flip, as designed. These are
baselines, not a claim about the real world. Not yet run: LoRA/SLM on these sets (needs a label
mapping for the binary trainer or a multi-class scorer).

### Block L multi-class LoRA (SYNTHETIC; `research/train_multiclass_l.py`, `research/results/block_l_lora_{sam,fin}.json`)
`MlxLoraTrainer` now takes `labels: [...]` and `score_multiclass()` returns a probability per label (softmax of
each label completion's log-prob, read from the model's logits; the binary scam/benign path is unchanged).
Qwen3-0.6B-bf16, LoRA, hyperparameters fixed before the run (3 epochs, batch 4, 8 layers, lr 1e-4), trained on
train only; scored once. One run per domain, no re-tuning. Accuracy, untuned base -> LoRA (TF-IDF in brackets):
| split | SAM n | SAM | finance n | finance |
|---|---|---|---|---|
| dev | 58 | 0.48 -> 0.55 [0.60] | 52 | 0.40 -> 0.46 [0.65] |
| held-out families | 95 | 0.47 -> 0.10 [0.43] | 83 | 0.30 -> 0.57 [0.19] |
| stream phase A | 46 | 0.48 -> 0.57 [0.54] | 40 | 0.38 -> 0.45 [0.65] |
| stream phase B | 99 | 0.22 -> 0.29 [0.37] | 69 | 0.23 -> 0.59 [0.49] |
| phase-B drift items | 32 | 0.00 -> 0.06 [0.09] | 29 | 0.00 -> 0.76 [0.45] |
Reading: the adapter did not learn the rules. SAM predicts mostly allow; finance predicts mostly deny, so
finance accuracy on held-out and drift items mostly reflects that those sets are deny-heavy (55% and 100%
deny), not understanding. Dev accuracy is below TF-IDF in both domains. Likely under-training (241 / 185 examples,
3 epochs, loss dominated by the constant JSON tokens) and a 0.6B model; untested. Not conclusions about SLMs:
one small model, one seed, synthetic data. The untuned "base" numbers are unprompted-format scoring, not a
zero-shot benchmark. Banking77 multi-class (77 labels) is not run: scoring 77 completions per query is costly.

### Block L2: PRE-REGISTRATION of one larger LoRA run (written and committed BEFORE the run; SYNTHETIC data)
Why: the first run (above) did not learn the rules. This follow-up is motivated by that outcome, so it is
disclosed as a second attempt, not an independent one. It is the LAST LoRA run on this model and data: whatever
it shows is reported, and no further variants are run on these sets.
Changes from v1 (everything else identical: Qwen3-0.6B-bf16, train split only, batch 4, 8 layers, lr 1e-4, seed 0):
1. Completion is the bare label word (`allow`/`deny`/`review`), so the training loss falls on the label instead of
   being dominated by constant JSON tokens (`bare_labels` option). The system prompt asks for one word.
2. Epochs 3 -> 10 (about 600 and 470 optimizer steps for SAM and finance, still minutes on this Mac).
Not changed: no larger model (a 1.7B bf16 download is over the 2 GB rule and would need approval), no new data.
Metrics (fixed now): accuracy and macro-F1 on dev, held-out families, stream phase A, phase B, drift items, each
next to the majority-class accuracy and the TF-IDF baseline above. Scored once; nothing chosen on test or stream.
Success (all required, per domain), judged on dev only:
  (a) dev macro-F1 of the LoRA >= the TF-IDF dev macro-F1 (SAM 0.534, finance 0.580);
  (b) it predicts all three labels at least once on dev (no single-class collapse).
Held-out-family and drift results are reported either way but are not part of the success test; a gain on
them only counts if it also beats the majority-class accuracy. If (a) or (b) fails in either domain, the conclusion
is "0.6B LoRA at this data size does not learn these rules", not a reason to retry.

### Block L2 RESULT (SYNTHETIC; run once as registered; `research/results/block_l_lora_{sam,fin}_v2.json`)
Success test (dev only): PASSED in both domains. SAM dev macro-F1 0.580 (>= TF-IDF 0.534), all three labels predicted
(deny 31, allow 18, review 9). Finance dev macro-F1 0.707 (>= 0.580), all three predicted (deny 27, allow 14, review 11).
Training took 345 s (SAM) and 266 s (finance). v1 (JSON completion, 3 epochs) failed both; the bare-label completion
and 10 epochs are the only changes, so the loss target and training length are the likely cause (not isolated).
| split | SAM n | maj | acc | macro-F1 | finance n | maj | acc | macro-F1 |
|---|---|---|---|---|---|---|---|---|
| dev | 58 | 0.36 | 0.59 | 0.58 | 52 | 0.40 | 0.71 | 0.71 |
| held-out families | 95 | 0.36 | 0.34 | 0.28 | 83 | 0.30 | 0.23 | 0.23 |
| stream phase A | 46 | 0.39 | 0.72 | 0.72 | 40 | 0.38 | 0.68 | 0.68 |
| stream phase B | 99 | 0.26 | 0.41 | 0.40 | 69 | 0.23 | 0.67 | 0.57 |
| drift items | 32 | 0.00 | 0.00 | 0.00 | 29 | 0.00 | 0.86 | 0.31 |
Not part of the success test, reported as is:
- Held-out families: below the majority-class accuracy in both domains (SAM 0.34 vs 0.36; finance 0.23 vs 0.30)
  and below the TF-IDF accuracy on SAM (0.43). The adapter learned the training families' rules and does not
  transfer to unseen families, mostly over-predicting deny (SAM 76/95) or allow (finance 59/83).
- SAM drift items (6 to 10 seat requests that the policy change flips to review): 0/32 correct, as expected for a
  model trained on phase-A rules; it has no way to know the policy changed. This is the drift problem the online
  learning path is meant to address.
- Finance drift items (reply-to mismatch fraud): 0.86 accuracy, but every one of these is deny and the model predicts
  deny on 25 of 29, with macro-F1 0.31 for a one-class set. "Always deny" would score 1.0, so this does not show it
  learned the new pattern. Not tested which cue it uses.
- Still one small model, one seed, synthetic rule-labelled data, labels not hand-verified. Per the registration, no
  further LoRA variants are run on these sets.

### Block L3: PRE-REGISTRATION of the online drift test (SYNTHETIC; written and committed BEFORE the run)
Question: when the world changes (SAM policy flip; finance reply-to fraud, phase B), does guarded online feedback
recover accuracy on the new cases without breaking the old ones? Script: `research/online_drift_l.py`.
Learner: hashing 1-2-gram multinomial logistic (SGD), a research-only stand-in because the shipped online TF-IDF and
Guard are binary and fix the vocabulary. LoRA is not used online (too slow, and the registered LoRA run is closed).
Setup (all fixed here): initial model trained on the phase-A train split (15 epochs). Phase-B stream items are
shuffled (10 shuffles); the first 60% are feedback, the last 40% are held aside and scored. Feedback labels are true,
or 20% randomly flipped to another label (poison run). Batches of 20, 5 passes each. Guard = the phase-A guard split;
a batch is kept only if guard accuracy does not drop by more than 0.02 (TOL). Near-duplicates of guard texts are not
trained on. Arms: static, online unguarded, online guarded, full retrain on train + the same clean feedback (reference).
Metrics: accuracy on held-aside drift items (SAM `S_limit/flip`, finance `F_replyto`), on other held-aside phase-B
items, on the guard set (forgetting) and on dev.
Primary success, per domain, clean labels, mean over the 10 shuffles (both required):
  (a) guarded drift-item accuracy exceeds static by >= 0.15 absolute;
  (b) guarded guard-set accuracy is within 0.03 of static (no meaningful forgetting).
Secondary, reported either way: the same for the unguarded arm; the 20%-flipped run (does the guard limit damage?);
batches accepted and rejected. Expected tension (stated in advance): the phase-A guard contains items whose
correct label changed under the new policy (SAM 6 to 10 seat requests), so a correct update can lower guard accuracy
and be rejected. If so that is a finding about guards under policy change, not a reason to change TOL.
Caveats fixed in advance: about 12 held-aside drift items per shuffle and the 10 shuffles overlap, so they are not
independent; one run, no tuning of TOL, passes, batch or learner; synthetic, rule-labelled, not hand-verified.

### Block L3 RESULT (SYNTHETIC; run once as registered; `research/results/block_l_online_drift.json`)
Mean accuracy over 10 shuffles on the held-aside last 40% of the phase-B stream (clean labels). "drift" = SAM
`S_limit/flip` / finance `F_replyto` items (about 12 per shuffle); "guard" = phase-A guard-set accuracy (forgetting).
| domain | arm | drift acc | other phase-B acc | guard acc | dev acc | batches kept/rejected |
|---|---|---|---|---|---|---|
| SAM | static | 0.18 | 0.60 | 0.63 | 0.57 | - |
| SAM | online unguarded | 0.73 | 0.55 | 0.46 | 0.37 | 3 / 0 |
| SAM | online guarded | 0.18 | 0.60 | 0.63 | 0.57 | 0 / 3 |
| SAM | full retrain (ref.) | 0.28 | 0.64 | 0.60 | 0.56 | - |
| finance | static | 0.33 | 0.46 | 0.55 | 0.58 | - |
| finance | online unguarded | 0.97 | 0.53 | 0.52 | 0.60 | 3 / 0 |
| finance | online guarded | 0.86 | 0.51 | 0.55 | 0.61 | 1.7 / 1.3 |
| finance | full retrain (ref.) | 0.95 | 0.56 | 0.57 | 0.67 | - |
20% flipped labels: SAM unguarded drift 0.52, guard 0.48, dev 0.43 (guarded rejected every batch, so unchanged);
finance unguarded drift 0.81, guard 0.52; finance guarded drift 0.90, guard 0.56, dev 0.61.
Pre-registered primary test (guarded drift gain >= 0.15 AND guard accuracy within 0.03 of static):
- Finance: PASSED. Drift 0.33 -> 0.86 (+0.53); guard 0.547 vs 0.548 static.
- SAM: FAILED. The guard rejected all 3 feedback batches, so the guarded model never changed (drift gain 0.00).
Reading:
- The expected tension happened. SAM's phase-A guard holds 6 to 10 seat approvals that the new policy turns into
  review, so a correct update lowers guard accuracy and is rejected. Unguarded learning does adapt (drift 0.18 -> 0.73)
  but at a cost: guard accuracy 0.63 -> 0.46 and dev 0.57 -> 0.37, i.e. it breaks the old policy it is meant to keep
  for non-drift items. A guard built from the old policy blocks a legitimate policy change; it would need a way to retire
  or relabel guard items when the policy is changed on purpose (not built, not tested).
- Finance: the guard let useful updates through (a new fraud pattern does not contradict old guard items), and under
  20% label noise the guarded arm was better than the unguarded one on both drift (0.90 vs 0.81) and guard accuracy
  (0.56 vs 0.52). That is one domain, one noise level, small n, and the noisy gap is small.
- Finance drift items are all deny, and other phase-B accuracy also rose, so part of the gain may be a general shift
  toward deny rather than the reply-to cue; not separated here.
- Full retrain is a reference, not a ceiling: it did not fix SAM (0.28), since train + 59 feedback items still holds
  mostly old-policy examples.
Single run per the registration; no tuning of TOL, passes, batch or learner was done.

### Block L3 CORRECTION (found while setting up the guard-relabel test; nothing new was run)
The L3 reading above said SAM's guard was rejecting updates because it holds 6 to 10 seat approvals that the new
policy turns into review. That was a guess I did not check, and it is wrong. Checked now: no guard item (SAM 131,
finance 115) changes label under the phase-B rules (`label_sam` / `label_fin` with phase B), and the phase-A generator
only produces approved requests of at most 5 seats, so the guard has no 6 to 10 seat items at all.
So SAM's guard rejected every batch for a different reason: interference. The linear n-gram model moves its weights
on many shared tokens, so fitting the flip items (6 to 10 seats -> review) lowers accuracy on ordinary guard items by
more than TOL. The result stands (guarded SAM never adapted; unguarded adapted and forgot); the cause given for it was wrong.
Consequence: a guard-relabel test as first framed (retire or relabel the guard items that the policy change affects)
has nothing to relabel here. Not run. A guard-side fix would have to address interference (for example a guard
that scores unchanged-behaviour items separately, or a learner with less interference), which is a different experiment.

### Block L4: PRE-REGISTRATION of an interference-aware guard test (SYNTHETIC; written and committed BEFORE the run)
Background (L3 and its correction): SAM's guarded arm accepted 0 of 3 batches although no guard item changes label under
the new policy; the likely cause is interference (fitting the flip items shifts shared n-gram weights and lowers accuracy
on ordinary guard items by more than TOL). Not yet tested. Disclosure: this is a third experiment motivated by the SAM
result, so it counts as exploratory; it is the last one on this question.
Single change, tested via `research/guard_replay_l.py`: REPLAY. Every candidate update fits the feedback batch plus an equal
number (ratio 1:1, fixed now) of items sampled from the phase-A train split (never from the guard). Everything else is
identical to L3: learner, stream, 10 shuffles (same seeds), 5 passes, batch 20, TOL 0.02, guard = phase-A guard split.
Arms: static, unguarded, guarded (both must reproduce the L3 numbers exactly, else the run is invalid), unguarded+replay,
guarded+replay. Clean-label and 20%-flipped runs.
Primary success, per domain, clean labels, mean over the 10 shuffles; all three required for the guarded+replay arm:
  (a) held-aside drift-item accuracy exceeds static by >= 0.15 absolute;
  (b) guard-set accuracy within 0.03 of static;
  (c) accuracy on the other held-aside phase-B items no lower than static - 0.03 (so it is not trading ordinary items for
      drift items).
Read: SAM passing means interference was the blocker and replay removes it for this learner. SAM failing means replay at
1:1 does not fix it here; the conclusion is recorded as such and no other ratio or setting is tried. Finance is a
no-harm check: it passed without replay, so replay must not break it.
Also reported either way: the unguarded+replay arm (does replay alone reduce forgetting?), batches accepted and
rejected, the 20%-flipped run. Caveats fixed in advance: about 12 held-aside drift items per shuffle, shuffles overlap,
one run, one learner, synthetic rule-labelled data not hand-verified; replay on a linear model does not tell us about LoRA.

### Block L4 RESULT (SYNTHETIC; run once as registered; `research/results/block_l_guard_replay.json`)
Validity check passed: the static, unguarded and guarded arms reproduce the L3 numbers exactly. Clean labels, mean of 10 shuffles:
| domain | arm | drift acc | other phase-B acc | guard acc | dev acc | batches kept/rejected |
|---|---|---|---|---|---|---|
| SAM | static | 0.18 | 0.60 | 0.63 | 0.57 | - |
| SAM | unguarded | 0.73 | 0.55 | 0.46 | 0.37 | 3 / 0 |
| SAM | unguarded + replay | 0.48 | 0.65 | 0.54 | 0.48 | 3 / 0 |
| SAM | guarded | 0.18 | 0.60 | 0.63 | 0.57 | 0 / 3 |
| SAM | guarded + replay | 0.20 | 0.61 | 0.63 | 0.56 | 0.2 / 2.8 |
| finance | static | 0.33 | 0.46 | 0.55 | 0.58 | - |
| finance | guarded | 0.86 | 0.51 | 0.55 | 0.61 | 1.7 / 1.3 |
| finance | guarded + replay | 0.94 | 0.59 | 0.58 | 0.64 | 2.2 / 0.8 |
Pre-registered primary test for guarded + replay ((a) drift gain >= 0.15, (b) guard within 0.03 of static, (c) other
phase-B items no lower than static - 0.03):
- SAM: FAILED on (a). Drift 0.184 -> 0.203 (+0.02); (b) and (c) held (guard 0.632, other 0.614). The guard still rejected
  2.8 of 3 batches, so the model barely moved.
- Finance: PASSED, no harm from replay (drift 0.94, guard 0.576, other 0.587).
Reading: replay did reduce forgetting when the guard was off (SAM unguarded guard-set accuracy 0.46 -> 0.54, dev 0.37 -> 0.48)
but it also cut the SAM drift gain from 0.73 to 0.48, and any update that learned the flip still cost more than 0.02 of
guard accuracy. For this linear learner on SAM the data show a trade-off between adapting to the policy flip and keeping
old-behaviour accuracy, not an interference problem that replay at 1:1 removes. Whether another replay ratio, a different
tolerance, or a learner with a separate head for the flipped rule would break the trade-off is untested. Per the
registration no other settings were run, and this ends the SAM guard question for this block. Finance is not informative
about it (new fraud pattern, no conflict with old items). Same caveats as L3: about 12 drift items per shuffle,
overlapping shuffles, one learner, synthetic labels not hand-verified; none of this says anything about LoRA.

### Block L5: PRE-REGISTRATION of the Banking77 LoRA runs (REAL data, CC BY 4.0; written and committed BEFORE the runs)
Script: `research/train_banking77_lora.py`. Model Qwen3-0.6B-bf16 with LoRA (mlx-lm), local, no API cost. Two views:
1. `security` (binary, grouping is OUR derived label): train on `security_train` (8,400); score `security_test` (2,799) and
   `security_test_heldout_intent` (1,236; seven intents never seen in training). Labels security / other.
2. `multiclass` (77 intents): train on `multiclass_train` (8,501); score the OFFICIAL test (3,079). The assistant answers
   with the intent name (underscores as spaces); the prediction is the highest-probability name among all 77, read from the
   model's logits (batched completion scoring added to `_mlx_score.py`; it matched the single-sequence scorer on a check
   except on one exact tie). The 77 names are not listed in the prompt.
Fixed now: 2 epochs, batch 8, 8 LoRA layers, lr 1e-4, bare-label completion, max sequence 256, 5% of train held inside
mlx-lm as its internal validation slice (so about 95% is trained on), seed 0. The official test and held-out intents are
scored once; `multiclass_val` is not used. One run per view; no re-runs or setting changes after seeing results.
Comparators (TF-IDF + logistic regression, earlier in this block): multiclass official test accuracy 0.888 (macro-F1 0.888);
security test accuracy 0.986 / macro-F1 0.931; security held-out intents accuracy 0.803 / macro-F1 0.685.
Primary success (both reported either way):
  (1) multiclass official-test accuracy >= 0.888 (the headline real-data result);
  (2) security held-out-intent macro-F1 >= 0.685 (does the SLM generalise to unseen intents better than bag-of-words).
Also reported: top-5 accuracy for the multiclass view, macro-F1, predicted-label counts. Not compared here: other
Banking77 results in the literature (different splits and setups), larger models, or an untuned base-model score
(the 77-way untuned score is skipped to save time). Caveats: one seed and one small model; the multiclass test is
the standard official split, but the security grouping is ours.

### Block L5 RESULT (REAL data, CC BY 4.0; run once as registered; `research/results/banking77_lora_{security,multiclass}.json`)
The security grouping is ours (not part of Banking77). Qwen3-0.6B + LoRA, one seed, settings exactly as registered.
| view | test set | n | LoRA acc | LoRA macro-F1 | TF-IDF acc | TF-IDF macro-F1 |
|---|---|---|---|---|---|---|
| security (binary) | test | 2,799 | 0.993 | 0.969 | 0.986 | 0.931 |
| | held-out intents | 1,236 | 0.807 | 0.741 | 0.803 | 0.685 |
| 77 intents | official test | 3,079 | 0.884 | 0.883 | 0.888 | 0.888 |
77-way top-5 accuracy 0.983. Most-predicted intents: top up by card charge 88, exchange via app 58, lost or stolen card 57.
Training time: security 1,206 s; 77-way about 16 min (adapter saved 14:16; the scoring run was restarted once after the
session ended and resumed from its per-chunk cache, so `train_seconds` is null in that file; nothing was retrained or re-scored).
Against the registered criteria:
  (1) multiclass official-test accuracy >= 0.888: NOT MET (0.884; about 13 fewer correct of 3,079). The gap is smaller than one
      standard error of an accuracy near 0.886 at n=3,079 (about 0.006), so read it as roughly tied with TF-IDF, not as better.
  (2) security held-out-intent macro-F1 >= 0.685: MET (0.741, accuracy about the same, 0.807 vs 0.803).
Reading: on real data the 0.6B LoRA model does not beat a bag-of-words baseline on the standard 77-way task at this budget
(2 epochs, 8 layers); it is ahead on the binary view, most clearly in macro-F1 on intents it never saw. Caveats: one seed, one
small model, no tuning; the 77 names were not in the prompt. No re-run or setting change follows from this result.

### Block L6: PRE-REGISTRATION of a TF-IDF-first cascade test (REAL Banking77 security view; written and committed BEFORE any cascade number is computed)
Idea (the user's): TF-IDF answers first; only messages it is unsure about go to the Qwen3-0.6B LoRA model. This is a research
test only; nothing is added to the SLMesh tool. An earlier LoRA-first cascade study on smishing data exists (block J step C,
`research/cascade_study.py`); this one is the reverse order (cheap model first) on Banking77, so it does not replace it.
Disclosure: motivated by results already seen (LoRA security test 0.993 / macro-F1 0.969, held-out intents 0.807 / 0.741;
TF-IDF 0.986 / 0.931 and 0.803 / 0.685). No new model is trained and no model is run again: the LoRA probabilities for both
test sets are already cached in `~/slmesh-work/banking77_lora/security/scores_*.jsonl` and are reused unchanged.
Setup (fixed now): TF-IDF + logistic regression with the same vectoriser and settings as `baseline_tfidf_l.py`, trained on
`security_train`. Its confidence is the larger of its two class probabilities. Items with confidence >= t are answered by
TF-IDF; the rest take the LoRA answer. Cost proxy: the share of items escalated to LoRA (no timing claims).
Threshold rule (fixed now, chosen WITHOUT the test sets): 5-fold stratified cross-validation (seed 0) on `security_train`
gives out-of-fold TF-IDF probabilities. Over t in {0.50, 0.51, ..., 0.99}, take the SMALLEST t whose out-of-fold accuracy on
items with confidence >= t is at least 0.995. If no t reaches 0.995, the cascade is not run and that is the result. The
guard split is not used (100 items is too few). The test sets are scored once with this one t.
Primary success (both reported either way):
  (1) on `security_test` (2,799): cascade accuracy >= LoRA-alone accuracy minus 0.002, AND at most 50% of items escalated;
  (2) on `security_test_heldout_intent` (1,236): cascade macro-F1 >= LoRA-alone macro-F1 minus 0.02 (a check that the cheap
      first pass does not hurt generalisation to unseen intents).
Also reported: TF-IDF-only, LoRA-only and cascade accuracy / macro-F1 on both sets, the share escalated, TF-IDF accuracy on the
items it answers, and a descriptive sweep over t (not used for any choice). One run; no re-runs or setting changes after seeing
results. Caveats: the security grouping is ours; one LoRA seed; the held-out intents are only seven, so (2) is noisy; a
cascade that passes here is not evidence for the multi-class view or for production use.
L6 note (added before any cascade number was computed; the setup is unchanged): a TF-IDF-first cascade is not new to this
project. The tool already supports it (`tfidf-lr` node as the cascade's first stage), and block G tested an LR-first rules
cascade on the smishing data (0.975 vs 0.942 for the security model alone, cost 1.7 vs 8.0, test n=120). L6 is therefore a
replication on a second real dataset with the LoRA model as the second stage, not a first test of the idea.

### Block L6 RESULT (REAL data, CC BY 4.0; security grouping is ours; run once as registered; `research/results/block_l6_cascade.json`)
Process note: the first launch stalled on an iCloud read and was killed with no output; the second was refused by the shell
(`timeout` is not installed on macOS) before the script started. Neither produced a number, so the run reported here is the
first and only one that computed results. Script: `research/cascade_l6.py`; LoRA answers are the cached L5 scores.

Threshold from out-of-fold TF-IDF on `security_train` only: t = 0.81 (OOF coverage 0.977, OOF accuracy 0.9954 on those items).

| Test set | TF-IDF only (acc / macro-F1) | LoRA only | Cascade at t = 0.81 | Share sent to LoRA |
|---|---|---|---|---|
| security_test (n=2799) | 0.986 / 0.931 | 0.993 / 0.969 | 0.994 / 0.971 | 2.6% |
| held-out intents (n=1236) | 0.803 / 0.685 | 0.807 / 0.741 | 0.826 / 0.733 | 12.9% |

Sanity check: TF-IDF only reproduces L5 (0.986 / 0.931). Criterion (1) MET: cascade accuracy 0.9939 ≥ LoRA 0.9932 − 0.002,
with 2.6% escalated (bar: ≤ 50%). Criterion (2) MET: held-out macro-F1 0.733 ≥ 0.741 − 0.02.
Reading: on in-distribution messages the cheap model answers 97% of items at 99.6% accuracy and the cascade matches LoRA while
calling it on about 1 item in 40. On unseen intents TF-IDF is confidently wrong more often (84.6% accuracy on the items it
keeps), so macro-F1 is 0.008 below LoRA alone; it is within the bar, not ahead. The sweep (descriptive only, not used for any
choice) shows higher t would have done better on held-out intents; that is an observation, not a new setting. Caveats as
registered: one LoRA seed, seven held-out intents, our security grouping. This replicates block G on a second real dataset.

### Block L7: PRE-REGISTRATION of a self-training stream test (REAL Banking77 security view; written and committed BEFORE the run)
Why: the tool should be plugged in and improve from use, without the user running training. Block H found per-batch online
SGD did not help and full retraining did (not tested with a guard). This tests the design the tool would ship: scheduled,
guard-gated full retraining of `tfidf-lr`. Research only; the tool is not changed by this block.
Setup (fixed now): binary security view, `security` mapped to the tool's positive class. Cold start: 500 messages drawn from
`security_train` (stratified, seed 0) train the first model. The rest of `security_train` arrives as a labelled stream in a
shuffled order; every 500 new labels a candidate is retrained from scratch on the seed plus all labels so far, with the same
procedure as `research/train_tfidf.py` (C chosen by 5-fold CV inside the data so far), exported to the tool's JSON format and
run through the tool's `TfidfLRBackend`. The guard is the tool's `Guard` (`slmesh/learn/guard.py`) with its default tol 0.01
on `security_guard` (100 items; never trained on).
Arms: static (cold-start model only) | scheduled retrain, unguarded | scheduled retrain, guarded | per-batch online updates
with the tool's `OnlineTfidf`, guarded (block H design, for comparison) | full train on all of `security_train` (reference).
Feedback noise: 0% and 20% (labels flipped at random). 5 stream orders (seeds 0-4). Each active model is scored on
`security_test` after every step (for the curve only; never used for a decision), and the final model also on
`security_test_heldout_intent`.
Primary success (all reported either way):
  (1) clean labels: guarded scheduled retrain, final `security_test` macro-F1 >= static + 0.02 (mean over 5 orders): it learns;
  (2) 20% noise: across all 5 orders, the guarded arm never accepts a version whose `security_test` macro-F1 is more than 0.01
      below the version it replaced: it does not get worse;
  (3) 20% noise: guarded final macro-F1 >= unguarded final macro-F1 (mean over 5 orders): the guard is worth having.
Also reported: versions accepted and rejected, the final gap to the full-train reference, and held-out-intent macro-F1.
One run; no re-runs or setting changes after seeing results. Caveats: labels in the stream are the dataset's labels (real
users label rarely and noisily; 20% flips are only a stand-in); one dataset; TF-IDF only, the LoRA model is not retrained here.

### Block L7 RESULT (REAL data, CC BY 4.0; security grouping is ours; label noise is simulated; run once as registered; `research/results/block_l7_self_training.json`)
Process note: a first launch with `.venv/bin/python` hung at 0% CPU reading `.venv` files from iCloud and was killed before it
printed anything. The run reported here used `/opt/homebrew/bin/python3.11` (outside iCloud; sklearn 1.9.0, numpy 2.4.6,
scipy 1.17.1), with the same script and settings. It is the first and only run that produced numbers.

Test macro-F1 on `security_test` (mean over 5 stream orders; 7,900 stream labels; none were skipped as near-duplicates of the guard set):

| Arm | Clean labels | 20% flipped labels |
|---|---|---|
| Static (cold start, 500 labels) | 0.689 | 0.689 |
| Retrain every 500 labels, no guard | 0.949 | 0.780 |
| Retrain every 500 labels, guarded | 0.949 | 0.792 |
| Online SGD, guarded (tool's OnlineTfidf) | 0.835 | 0.801 |
| Full train, clean labels (reference) | 0.949 | – |

Criterion (1) MET: guarded retraining on clean labels reaches 0.949 from 0.689 (bar: static + 0.02), equal to full training.
Criterion (2) NOT MET: with 20% wrong labels the guard accepted a worse version in 2 of 5 orders (order 0 at 6,000 labels:
0.813 → 0.788; order 3 at 3,500 labels: 0.689 → 0.671). Criterion (3) MET: 0.792 vs 0.780 for no guard. Most of that gap
is one order (order 1), where the guard rejected all 16 candidates and kept the cold start at 0.689 while the unguarded
model fell to 0.627. Over the other four orders the two arms are about equal.
Guarded retraining accepted 7–13 of 16 candidates with clean labels and 0–10 with noisy labels. Under noise the CV step
picked C = 1, not 100, which smooths out some of the noise.
Reading: from clean labels, scheduled full retraining with the guard learns as well as training on everything at once. With
20% wrong labels the guard sometimes blocks a bad model but does not reliably stop a model getting worse. A 100-item guard
with tol 0.01 (one item) cannot see test-F1 drops of 0.02. Descriptive only, not a criterion: the online arm's held-out-intent
macro-F1 (0.79 clean, 0.81 noisy) is above full training (0.74), while its test macro-F1 is lower. This is not explained
here and is not a finding. Caveats as registered: simulated noise, one dataset, TF-IDF only.

### Block L8: PRE-REGISTRATION of a stronger-guard self-training test (REAL Banking77 security view, simulated label noise; written and committed BEFORE the script exists and before any L8 number is computed)
Why (outcome-motivated follow-up, disclosed): L7 criterion (2) failed. With 20% wrong labels the 100-item guard accepted a
worse model in 2 of 5 orders. Likely cause (from the guard's design, not from new numbers): the test set is 5.5% security.
Macro-F1 there moves with small changes in the false-positive rate on "other", and a guard with 60 "other" items cannot see
a 1% false-positive change. L8 asks whether a larger trusted guard with the strictest tolerance the tool allows stops
noisy labels from making the model worse.
Setup: same as L7 (cold start 500 stratified from `security_train`, seed 0; full retrain every 500 labels by the
`train_tfidf.py` procedure; exported to the tool JSON and scored by `TfidfLRBackend`), except:
- Trusted guard: 1,000 items drawn stratified (seed 0) from `security_train` minus the cold-start seed. Their labels are
  never flipped (a curated set). The stream is the remaining 6,900 items, still filtered by the tool's near-duplicate rule
  against the guard in use (count reported).
- Orders 0–9 (10 orders; 0–4 are the orders L7 used, 5–9 are new); noise 0% and 20%, flips drawn as in L7.
- In each order every arm sees the same candidate sequence; only the acceptance rule differs:
  unguarded | A: L7 guard (`security_guard`, 100 items, tol 0.01) | **B (primary): 1,000-item guard, tol 0.001 = 1/n** |
  C: 1,000-item guard, tol 0.01 (descriptive, separates size from tolerance).
Criteria (arm B only; `security_test` is used only for scoring):
  (1) 20% noise: in none of the 10 orders does B accept a version whose test macro-F1 is more than 0.01 below the version it
      replaced;
  (2) clean labels: B's final test macro-F1, mean over 10 orders, is at least static + 0.02 (it still learns);
  (3) 20% noise: B's final test macro-F1, mean over 10 orders, is at least the unguarded arm's.
Also reported: accepted and rejected counts, held-out-intent macro-F1, and the same drop count for A and C (descriptive).
One run; no re-runs or setting changes after seeing results. If (1) fails, the tool's automatic retraining (TOOL_PLAN S2)
stays opt-in for trusted labels. Caveats: a 1,000-item trusted set is a lot for a user to supply, so a pass would be followed
by a guard-size test; the noise is simulated random flips; one dataset; TF-IDF only; the guard comes from training data
(the test sets are not touched).

### Block L8 RESULT (REAL data, CC BY 4.0; security grouping is ours; label noise is simulated; run once as registered; `research/results/block_l8_stronger_guard.json`)
Run with `/opt/homebrew/bin/python3.11`, as L7 was. Script: `research/self_training_l8.py`, which reuses L7's training and
scoring functions. Interpretation of the registration, decided before the run and disclosed: the arms share one candidate
sequence, so stream texts that near-duplicate a text of either guard were dropped (82 of 6,900). The 1,000-item guard has
55 security items. Static (cold start) test macro-F1 is 0.689, the same as L7.

Final test macro-F1, mean over 10 orders (in brackets: orders in which the arm accepted a version more than 0.01 worse):

| Arm | Clean labels | 20% flipped labels |
|---|---|---|
| Unguarded | 0.953 | 0.734 |
| A: 100-item guard, tol 0.01 (as in L7) | 0.953 (0) | 0.792 (0) |
| **B: 1,000-item guard, tol 0.001 (primary)** | **0.831 (0)** | **0.689 (0)** |
| C: 1,000-item guard, tol 0.01 | 0.954 (2) | 0.689 (0) |

Criterion (1) MET, but only because B accepted no candidate at all in any of the 10 noisy orders; it kept the cold-start
model. Criterion (2) MET (0.831 ≥ 0.709), although B also blocked most clean updates: 0–5 of 14 accepted, against 7–13 for
A. It ended 0.12 below unguarded, and two clean orders never left the cold start. Criterion (3) NOT MET: 0.689 < 0.734.
Reading: the larger, stricter guard stops the model getting worse by stopping it from changing. That is not a usable
self-training rule. Likely reason (not tested): the guard needs every class's recall to stay within tol, so any candidate
that trades a little benign recall for more scam recall is rejected. With 55 security items, losing one is a 0.018 drop,
which is above both tolerances. Descriptive only, not a criterion, and from a different stream than L7: arm A had no bad
acceptances in these 10 orders and beat unguarded under noise (0.792 vs 0.734), whereas in L7 it had 2 in 5 orders. Arm C
on clean labels accepted a worse version in 2 orders. So a bigger guard by itself did not remove bad acceptances.
Consequence: TOOL_PLAN S2 stays opt-in for trusted labels. The current acceptance rule (every metric within tol) looks like
the limit, not the guard size. A next test would need a different rule (for example a paired comparison on guard macro-F1
with a confidence bound); it is not registered.

### Block L9: PRE-REGISTRATION of a paired-comparison acceptance rule (REAL Banking77 security view, simulated label noise; written and committed BEFORE the script exists and before any L9 number is computed)
Why (outcome-motivated follow-up to L7 and L8, disclosed): the tool's acceptance rule (log-loss and each class's recall
within tol) let worse models through with a 100-item guard (L7). With a 1,000-item guard at tol 1/n it blocked nearly all
learning (L8). L9 tests a rule that judges the one number we care about, with its uncertainty, instead of requiring every
metric to stay within tol.
Rule R (research code only; the tool's Guard is not changed unless L9 passes): on the guard set, predictions use threshold
0.5. Let d = guard macro-F1(candidate) − guard macro-F1(live). Draw 1,000 paired bootstrap resamples of the guard items
(numpy seed = the stream step's label count) and take the 5th percentile of d over the resamples. Accept the candidate if
d > 0 and that 5th percentile is ≥ −0.01. In words: it looks better, and we are 95% sure it is not more than 0.01 worse.
Setup: exactly as L8 (cold start 500, 1,000-item trusted guard drawn as in L8, retrain every 500 labels, the same
near-duplicate filter against both guards, noise 0% and 20%), with 20 orders: 0–9 (already seen in L8) and 10–19 (new).
Every arm sees the same candidate sequence.
Arms: unguarded | A: the tool's current rule, 100-item guard, tol 0.01 (L7/L8 arm A) | **R1000 (primary): rule R on the
1,000-item guard** | R100: rule R on the 100-item guard (descriptive).
Criteria (R1000 only; `security_test` is used only for scoring; means over all 20 orders):
  (1) 20% noise: in none of the 20 orders does R1000 accept a version whose test macro-F1 is more than 0.01 below the version
      it replaced;
  (2) clean labels: R1000's final test macro-F1 is at least unguarded − 0.02. This is stricter than L8's "static + 0.02",
      which L8 showed can be met without learning much; the bar was changed before any L9 number exists;
  (3) 20% noise: R1000's final test macro-F1 is at least the unguarded arm's.
Also reported: accepted and rejected counts per arm, held-out-intent macro-F1, bad-acceptance counts for A and R100, and the
results split by orders 0–9 and 10–19.
One run; no re-runs or setting changes after seeing results. If all three criteria pass, rule R becomes a candidate for the
tool's Guard (TOOL_PLAN S2), behind its own tests. Caveats: simulated random flips; one dataset; TF-IDF only; the bootstrap
seed and the 0.01 margin are fixed here and not tuned.

### Block L9 RESULT (REAL data, CC BY 4.0; security grouping is ours; label noise is simulated; run once as registered; `research/results/block_l9_paired_rule.json`)
Run with `/opt/homebrew/bin/python3.11`. Script: `research/self_training_l9.py`. Its vectorised macro-F1 was checked against
sklearn on random arrays before the run; no experiment data was used for that check. Determinism check: for orders 0–9
arm A gives the same per-order numbers as in L8.

Final test macro-F1, mean over 20 orders (in brackets: orders in which the arm accepted a version more than 0.01 worse):

| Arm | Clean labels | 20% flipped labels |
|---|---|---|
| Unguarded | 0.953 | 0.745 |
| A: tool's current rule, 100-item guard | 0.952 (2) | 0.798 (1) |
| **R1000: paired-bootstrap rule, 1,000-item guard (primary)** | **0.938 (0)** | **0.790 (1)** |
| R100: paired-bootstrap rule, 100-item guard | 0.947 (1) | 0.752 (0) |

Criterion (1) NOT MET: in noisy order 4 R1000 accepted the very first candidate (500 stream labels), which took test macro-F1
from 0.689 to 0.641. It made no other bad acceptance in 20 noisy and 20 clean orders. Criterion (2) MET: 0.938 ≥ 0.953 − 0.02.
Criterion (3) MET: 0.790 vs 0.745. The split by orders (0–9 seen in L8, 10–19 new) shows the same picture in both halves.
Reading: no acceptance rule tested so far (L7–L9) guarantees "never gets worse" under 20% random label flips. Every guarded
arm improves the average over no guard by about 0.05 macro-F1, and the bad acceptances are rare: 0–2 per 20 orders,
mostly 0.01–0.05. The new rule R did not do clearly better than the tool's current rule A. On noisy labels A was
slightly higher (0.798 vs 0.790, descriptive). On clean labels R1000 made fewer bad acceptances (0 vs 2) but learned a little
less (0.938 vs 0.952). So there is no evidence to replace the tool's Guard rule.
Consequence: TOOL_PLAN S2 can ship as opt-in, with the existing guard, numbered versions and rollback, described
honestly. It improves on no guard on average but can occasionally accept a worse version under noisy labels.
"Never gets worse" is not supported by L7–L9.

### Block L10: PRE-REGISTRATION of a multi-seed check of the Banking77 LoRA results (REAL data, CC BY 4.0; written and committed BEFORE the runs)
Why: every LoRA result so far is one seed. L5's two conclusions (the security view generalises to unseen intents
better than TF-IDF; 77-way is roughly tied with TF-IDF) should be checked across seeds before the tool or a paper
relies on them.
Setup: `research/train_banking77_lora.py` exactly as registered in L5 (same data, prompt, hyperparameters, scorer). The
only change is `seed` = 1 and 2 (it sets both mlx-lm's seed and the shuffle of the internal validation slice). Runs:
security seed 1, security seed 2, multiclass seed 1, multiclass seed 2, in that order. Seed 0 is L5's existing result.
Adapters and caches go to `~/slmesh-work/banking77_lora/<view>_seed<s>/`; results to
`research/results/banking77_lora_<view>_seed<s>.json`. Each test set is scored once per seed.
Criteria (TF-IDF comparators from L5; TF-IDF is deterministic):
  (1) security held-out-intent macro-F1 ≥ 0.685 for every one of seeds 0, 1 and 2;
  (2) 77-way official-test accuracy, mean over seeds 0–2: "ahead" if ≥ 0.894, "behind" if ≤ 0.882, otherwise "tied"
      (0.888 ± 0.006, about one binomial standard error at n = 3,079);
  (3) security test accuracy, mean over seeds 0–2, ≥ 0.986 (TF-IDF).
Also reported: mean and standard deviation over seeds for every metric. The L6 cascade is not re-run here.
One run per seed and view; no re-runs or setting changes after seeing results. A run that crashes before writing a
result is resumed from its cache; that is not a re-run. Caveats: three seeds is still few; one small model; the security
grouping is ours.

### Block L11: PRE-REGISTRATION of seeds 3 and 4 for the Banking77 LoRA runs (REAL data, CC BY 4.0; RESULT-MOTIVATED follow-up to L10, disclosed; written before any L11 run)
Why (result-motivated, disclosed): in L10 the security view's held-out-intent macro-F1 spread over seeds 0–2 was
0.718–0.762, about 4.4 points. That is more than "a few points", the threshold set beforehand for adding seeds. The
decision to add seeds was taken after seeing those three security numbers, and before any L10 multiclass number existed.
Both views get the same two extra seeds, so the 77-way result also rests on five seeds.
Setup: identical to L10 (`research/train_banking77_lora.py --seed S`, S = 3 and 4). Order: security 3, security 4,
multiclass 3, multiclass 4. The runs start only after L10's last run ends.
Criteria (over seeds 0–4; L10's verdicts on seeds 0–2 stand as registered and are reported separately):
  (1) security held-out-intent macro-F1 ≥ 0.685 for every one of the five seeds;
  (2) 77-way official-test accuracy, mean over seeds 0–4: "ahead" if ≥ 0.894, "behind" if ≤ 0.882, otherwise "tied";
  (3) security test accuracy, mean over seeds 0–4, ≥ 0.986.
Also reported: per-seed values, mean, standard deviation and a 95% t-interval for each metric. One run per seed and view,
no re-runs; a crashed run is resumed from its cache. No further seeds are added on the basis of L11's results.
Caveats: five seeds of one small model; the security grouping is ours.

### Block L10 and L11 RESULT (REAL data, CC BY 4.0; security grouping is ours; one run per seed and view as registered; `research/results/banking77_lora_{security,multiclass}[_seed1..4].json`)
Seeds 0–4 for both views are complete. Seed 0 is L5's result; seeds 1–4 are L10 (1, 2) and L11 (3, 4). Per-seed values:

| Metric | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| Security test accuracy | 0.9932 | 0.9943 | 0.9921 | 0.9914 | 0.9914 |
| Security test macro-F1 | 0.9686 | 0.9723 | 0.9627 | 0.9580 | 0.9616 |
| Security unseen-intent accuracy | 0.8074 | 0.8180 | 0.8382 | 0.8180 | 0.8447 |
| Security unseen-intent macro-F1 | 0.7410 | 0.7175 | 0.7624 | 0.7184 | 0.7873 |
| 77-way test accuracy | 0.8837 | 0.9045 | 0.8928 | 0.8905 | 0.8694 |
| 77-way macro-F1 | 0.8826 | 0.9045 | 0.8939 | 0.8885 | 0.8679 |
| 77-way top-5 accuracy | 0.9825 | 0.9841 | 0.9841 | 0.9776 | 0.9802 |

Mean, SD and 95% t-interval (df = n − 1):

| Metric | Seeds 0–2 (L10) | Seeds 0–4 (L11) |
|---|---|---|
| Security test accuracy | 0.9932, SD 0.0011, [0.9905, 0.9959] | 0.9925, SD 0.0013, [0.9909, 0.9940] |
| Security unseen-intent macro-F1 | 0.7403, SD 0.0225, [0.6845, 0.7961] | 0.7453, SD 0.0299, [0.7082, 0.7824] |
| 77-way test accuracy | 0.8937, SD 0.0104, [0.8678, 0.9196] | 0.8882, SD 0.0129, [0.8722, 0.9042] |

Verdicts, exactly as registered:
- L10 (seeds 0–2): (1) MET, every seed ≥ 0.685 (minimum 0.7175). (2) TIED: mean 0.89367 is below the 0.894 "ahead" line
  by 0.0003 and above the 0.882 "behind" line. (3) MET, mean 0.9932 ≥ 0.986.
- L11 (seeds 0–4): (1) MET, every seed ≥ 0.685 (minimum 0.7175). (2) TIED: mean 0.88818. (3) MET, mean 0.9925 ≥ 0.986.
Reading: against the registered comparators, the security view generalises to unseen intents better than TF-IDF's
0.685 in all five seeds, and its test accuracy is clearly above TF-IDF's 0.986 (the interval [0.9909, 0.9940] excludes it). The 77-way model is
roughly tied with TF-IDF's 0.888; the five-seed mean 0.8882 equals it to three decimals. The seed spread is large:
unseen-intent macro-F1 runs 0.718–0.787 (6.9 points) and 77-way accuracy 0.869–0.905 (3.5 points), so any single-seed
number in L5 or the README should be read with that spread.
Descriptive note, not a registered criterion: the tool's shipped TF-IDF example (L7 full-train reference, S1) scores
0.737 on the same unseen-intent set. That is inside the LoRA's 95% interval [0.7082, 0.7824], so against that stronger
TF-IDF the unseen-intent advantage is not established. The registered 0.685 comparator and the 0.737 reference are
different TF-IDF training setups; they were not reconciled here.

Process notes (disclosure). Runs used `/opt/homebrew/bin/python3.11`; none was re-run. A crashed run was resumed from its
cache, which the registration allows.
- Multiclass seed 1: the scorer crashed at 12:05 on 22 Nov (out of swap; the MLX buffer cache grew to 24 GB). I killed the
  chunk in flight, which lost about 15 minutes of work; 1,500 saved scores were kept. I then fixed the scorer
  (`mx.clear_cache()` per item, commit `f192ead`) and resumed. The fix was checked bit-identical on 4 items × 77 labels,
  a small sample, not the whole run. Seed 1's first 1,500 test scores came from the old scorer and the rest from the new one.
- A Mac restart around 10:45 on 22 Nov killed the overnight queue; it was resumed from cache.
- A second restart (log silent 18:06 on 22 Nov to boot at 19:17 on 23 Nov) killed multiclass seed 3 during test scoring at
  900 of 3,079 items. It resumed from cache at 19:23 and finished at 20:34. Seed 4 followed and ended at 22:28.
- Order of events for L11: the extra seeds were added after seeing three security numbers (disclosed in L11's registration).
  Both views got the same two seeds. No further seeds were added.
Caveats: five seeds of one small model (Qwen3-0.6B with LoRA); the security grouping is ours; the 95% intervals assume
roughly normal seed-to-seed variation, which five points cannot check.

### Block L12: PRE-REGISTRATION of a mlx-lora vs peft-lora agreement check on the smishing guard set (REAL data; written and committed BEFORE the run)
Why: the new cross-platform `peft-lora` trainer (transformers + peft) is meant to be a drop-in for `mlx-lora`, so a guard
can compare candidates from either one. That needs its scoring to read the same probabilities and its training to land in
the same place. This is a check of the implementation, not a model-quality claim.
Data: `research/data/smishing_guard_v1.jsonl` (100 labelled messages; never trained on); training examples are
`smishing_v0_train.jsonl` turned into chat examples by the tool's own `export_sft` with the classify node of
`research/mesh.sms.tune.yaml`, dropping near-duplicates of the guard and of `smishing_v0_test.jsonl`. Both trainers use the
same base weights (`mlx-community/Qwen3-0.6B-bf16`, from the local cache) and the same hyperparameters
(epochs 3, batch 4, num_layers 8, learning rate 1e-4, val_frac 0.15, seed 0; rank 8, scale 20). The peft run uses its
defaults for this machine (`device: auto` = MPS, `dtype: auto` = bfloat16).
Script: `research/peft_agreement_l12.py`. One run of each:
  A. No training: both scorers score the 100 guard texts with the base model. A decision is p(scam) ≥ 0.5.
  B. Each trainer trains once on the same examples, then scores the guard.
  C. Reference only, not a criterion: a second `mlx-lora` run with seed 1, scored the same way. It shows how much two
     runs of the same trainer disagree, which is the floor for B1.
Criteria (decided now, before any number exists):
  (A1) base-model decision agreement between the two scorers ≥ 0.98 (98 of 100);
  (A2) median |difference in logit(p)| between the two scorers ≤ 0.25;
  (B1) decision agreement between the mlx-lora adapter and the peft-lora adapter ≥ 0.95;
  (B2) guard accuracy of the two adapters within 0.03 of each other.
Also reported: accuracy and log-loss of every run, the maximum logit difference, and the indices of disagreeing items.
No re-runs and no settings changed after seeing results; a crash is resumed from the cache in `~/slmesh-work/l12/`.
Caveats: 100 items (one item = 0.01), one seed, one base model; the two adapters come from different numerics (MLX vs
torch/MPS in bfloat16) and different batch order, so some disagreement on borderline messages is expected.

### Block L12 RESULT (REAL data; run once as registered; `research/results/block_l12_peft_agreement.json`)
Run with `~/slmesh-work/venv-peft/bin/python research/peft_agreement_l12.py`; 165 training examples, 100 guard items. peft ran on
MPS in bfloat16. Nothing crashed and nothing was re-run.

| | Result | Criterion | Verdict |
|---|---|---|---|
| A1 base decision agreement (mlx vs peft scorer) | 0.97 (97/100) | ≥ 0.98 | NOT MET (one item short) |
| A2 base median abs logit difference | 0.208 (max 0.963) | ≤ 0.25 | MET |
| B1 adapter decision agreement (mlx vs peft) | 0.87 (13 disagree) | ≥ 0.95 | NOT MET |
| B2 guard accuracy gap | mlx 0.97, peft 0.84 (gap 0.13) | ≤ 0.03 | NOT MET |

Reference (not a criterion): two `mlx-lora` runs that differ only in seed agree on 0.93 of guard decisions, and their
accuracies are 0.97 and 0.92. Base-model accuracy is 0.78 (mlx) and 0.79 (peft). Log-loss: mlx 0.118, mlx seed 1 0.378,
peft 0.662.
Reading: the scorers read nearly the same probabilities from the untrained model (A2 met, A1 off by one item). After
training, the two adapters agree on 87% of decisions and the peft adapter is much worse on the guard (0.84 vs 0.97). The
training logs do not show a difference: the validation loss is the same in both runs at the last evaluations (0.011 at
iteration 104 and 0.009 at iteration 106), and the final train loss is about 0 in both. So the gap appears only on the guard,
not in the training objective. One seed each, so seed noise can account for part of it (the mlx seeds alone differ by 5
points), but it is larger than that. Also, my B1 threshold of 0.95 was set above what two mlx runs achieve (0.93), which was
not known when I registered it; the criterion stands as registered. Conclusion: the peft-lora trainer does not yet match
mlx-lora's decisions, and the cause is not established. L13 is a registered diagnostic.

### Block L13: PRE-REGISTRATION of a diagnostic for the L12 gap (REAL data; RESULT-MOTIVATED follow-up to L12, disclosed; written before the run)
Why (result-motivated, disclosed): in L12 the peft-lora adapter scored 0.84 on the guard against 0.97 for mlx-lora although
validation loss matched. Three explanations are open: (a) bfloat16 inference on MPS loses precision when the adapter is
applied, (b) bfloat16 training on MPS, (c) seed noise. L13 separates them. It changes no L12 result.
Runs (one each; same data, hyperparameters and guard as L12; `research/peft_diagnose_l13.py`):
  D1. L12's peft adapter, no new training, scored in float32 on CPU.
  D2. peft-lora trained in float32 on MPS (seed 0), scored in float32 on MPS.
  D3. peft-lora trained and scored exactly as in L12 (bfloat16, MPS) but with seed 1.
Criteria, decided now: let M = 0.97, the guard accuracy of L12's mlx-lora adapter.
  (D1) float32 rescoring of the same adapter reaches accuracy ≥ M − 0.03 = 0.94: the loss in L12 was bf16 inference;
  (D2) float32 training and scoring reaches accuracy ≥ 0.94: bf16 training or scoring matters;
  (D3) reported against L12's peft run (0.84): if the two peft seeds differ by more than 0.05, seed noise is large enough to
       explain a gap of this size.
Also reported: log-loss, agreement with L12's mlx adapter for D1–D3. No re-runs and no settings changed after seeing results.
If none of D1/D2 reaches 0.94 and D3 is also low, the peft trainer is treated as not matching mlx-lora and the cause as open.
Caveats: 100 guard items; one seed per run; bf16/fp32 are the only numerics varied.

### Block L13 RESULT (REAL data; run once as registered; `research/results/block_l13_peft_diagnostic.json`)
Same 165 training examples, hyperparameters and 100-item guard as L12; M = 0.97 (L12 mlx-lora adapter).

| Run | Guard accuracy | Log-loss | Agreement with L12 mlx | Criterion |
|---|---|---|---|---|
| L12 peft (bf16, MPS), for reference | 0.84 | 0.662 | 0.87 | |
| D1: same adapter rescored in float32 on CPU | 0.84 | 0.674 | 0.87 | needs ≥ 0.94: NOT MET |
| D2: float32 training and scoring on MPS | 0.83 | 0.401 | 0.86 | needs ≥ 0.94: NOT MET |
| D3: bf16 as in L12, seed 1 | 0.90 | 0.267 | 0.93 | differs from L12 peft by 0.06 > 0.05: MET (seed gap large) |

Reading: (a) is excluded: rescoring the same adapter in float32 on CPU gives the same decisions (agreement 1.00 with the bf16 scoring) and the
same accuracy, so the bf16 scorer is not losing anything. (b) is excluded as the cause: float32 training did not help (0.83).
(c) is supported: a second peft seed scores 0.90, six points above the first, and agrees with the mlx adapter on 0.93 of
decisions, the same as two mlx seeds agree with each other (0.93). Across runs the peft-lora guard accuracies are 0.84, 0.83 and
0.90 and the mlx-lora ones are 0.97 and 0.92. All three peft runs are at or below both mlx runs, but with 2–3 runs per
trainer and 100 guard items (one item = 0.01) this does not show that peft-lora is worse, and it does not show that it is
equal. Result-motivated follow-up of L12, disclosed; no L12 verdict is changed. L12's B1 and B2 stay NOT MET as registered.
Not done: a larger comparison (more seeds on the 600-item `smishing_eval2_v1.jsonl`), which would need its own registration.

### Router headroom check (descriptive, not a registered experiment; 2026-11-24; `research/router_records.py`)
Question asked before any router experiment: on the recorded smishing runs, could a router beat the best fixed route? Table built
from `real-sms-v1/cascade/{dev,eval2}_records.json` with the routes small (B-lora), sec (B-sec), cascade @0.6 and gated @0.6; the
recorded arms contain no runs of `big` or `small>sec`. Reward is `RewardConfig`'s default. Result: dev (200) best route `small`
0.9925, oracle 0.9925, no message where another route is better; eval2 (600) `small` 0.9742, oracle 0.9790, another route better on
2 messages. I looked at the eval2 oracle on purpose, to see whether an experiment was worth registering, and before registering
one. Reading: the first stage is already near-perfect on these messages, so a router has almost nothing to learn here, and an
RL-versus-supervised router comparison on this data could not show a difference. Next step if the router line is pursued: find or
build a task where the first stage is weak (candidate: Banking77 security view on unseen intents), measure the headroom there
first, and register the experiment only if it is large enough.

### Block M1: PRE-REGISTRATION of a router headroom measurement on Banking77 security, unseen intents (REAL data, CC BY 4.0; written and committed BEFORE the run)
Why: the router headroom check on the smishing runs (above) found nothing to learn, because the first stage is already near-perfect there.
A router can only help where a cheap first stage is weak and a stronger one is better on some messages. The Banking77 security view
on unseen intents is such a case by construction (the LoRA's macro-F1 is about 0.72 there, L5/L10/L11). This block measures whether a
router would have headroom, with no training of any router and no GPU.
Data: `research/data/banking77_v1/security_test_heldout_intent.jsonl`, 1,236 messages, security -> scam and other -> benign. Not
used for training anything here.
Routes and costs (cost units from `slmesh/cards`): small = the Banking77 LoRA security view, verdict scam iff p(security) ≥ 0.5, from the
cached scores of seeds 0–4 (cost 1.0); big = `qwen2.5:7b-instruct` through Ollama, temperature 0, the LoRA's own system prompt, answer
parsed as the first word security/other (cost 8.0). The prompt and parsing are fixed now. An unparsable answer counts as a wrong
verdict, and the share is reported. Reward: `RewardConfig` defaults (right +1, missed scam -1, false alarm 0, minus 0.3 x cost/40).
Script: `research/router_headroom_m1.py`. One run; the 7B answers are cached so a crash resumes.
Measure, per LoRA seed: reward of always-small, always-big, and the oracle (best of the two per message); headroom H = oracle reward −
max(always-small, always-big). Descriptive only, no selection: the reward and cost of a confidence cascade (small if its confidence
is at least τ, else big) for τ in 0.6, 0.7, 0.8, 0.9, 0.95, 0.99.
Gate (decided now): the router line is worth a trained-router experiment only if H ≥ 0.05 for seed 0 and the median H over seeds 0–4 is
≥ 0.05. Why 0.05: if about 5% of messages differ by 2 reward units between routes, the standard error of a mean-reward difference at
n = 1,236 is about 0.013, so 0.05 is roughly four standard errors, and a real router captures only part of the oracle's gain. If the
gate fails, the router line is closed for this task. If it passes, the next step is a separate registration; it does not start a GPU rental.
Caveats: an oracle is an upper bound no router reaches; one big model and one prompt; the unseen-intent set is a distribution shift
chosen to make the first stage weak, so the answer applies to shifted data, not to in-distribution traffic; cost units are the cards'
relative figures, not measured dollars.

### Block M1 RESULT (REAL data, CC BY 4.0; run once as registered; `research/results/block_m1_router_headroom.json`)
Run with `/opt/homebrew/bin/python3.11 research/router_headroom_m1.py`; 1,236 unseen-intent messages; the 7B model's answers were
cached as they came and nothing crashed. 5 of 1,236 answers (0.4%) could not be parsed and count as wrong.

| LoRA seed | always-small reward | always-big (7B) | oracle (best of the two) | headroom H |
|---|---|---|---|---|
| 0 | 0.658 | 0.816 | 0.917 | 0.101 |
| 1 | 0.629 | 0.816 | 0.908 | 0.092 |
| 2 | 0.675 | 0.816 | 0.927 | 0.110 |
| 3 | 0.630 | 0.816 | 0.908 | 0.092 |
| 4 | 0.708 | 0.816 | 0.924 | 0.108 |

Gate: H(seed 0) = 0.101 ≥ 0.05 and the median over seeds = 0.101 ≥ 0.05, so the gate PASSES: on unseen intents there is room for a
router. In all five seeds the 7B is the best fixed route (0.816, cost 8), and the oracle reaches 0.91–0.93 at an average cost of
1.9–2.1, because the small model is wrong on different messages than the big one (the two verdicts differ on 217–259 of 1,236
messages). The small model's weakness is scam recall: 0.38–0.56, against 0.87 for the 7B.
Descriptive, not a selected result: a confidence cascade (seed 0) goes from reward 0.682 at cost 1.3 (τ = 0.6, 4% to the big model)
to 0.834 at cost 4.5 (τ = 0.99, 51% to the big model). The τ = 0.99 point already beats always-big (0.816) at about half its cost,
so a simple confidence threshold captures part of the headroom, and any trained router has to beat a threshold chosen on separate
data, not only the fixed routes. These τ values were looked at on the same messages as the result, so they are optimistic.
Not shown: that any router can reach the oracle. The oracle knows which route is right; a router sees only the text.
Limits: the unseen-intent set is a shift chosen to make the first stage weak, so this says routing could help under shift, not on
in-distribution traffic; one 7B model and one prompt; the router must be trained and tested on messages the small model has not
trained on, so the held-out-intent messages have to be split before any router is trained (by intent, to prevent leakage).

### Block M2: PRE-REGISTRATION of a trained-router experiment on Banking77 security (REAL data, CC BY 4.0; written and committed BEFORE any stage runs)
Question (RQ5, narrowed): can a router trained from per-message outcomes choose between a cheap small model and a strong big
one better than the simple rules available without training, and does an RL-trained router (Agent Lightning) beat a supervised
one trained on the same data?
Why the design is cross-fitted. M1 found headroom (0.09–0.11) but on only 7 unseen intents (2 security, 5 other). A split of 7
intents leaves one or two intents per test set, so results would depend on which intents are held out and 1,236 messages would be
7 clusters. So the small model is retrained six times, each time without one fold of intents, which gives every Banking77 message
an outcome from a small model that never saw its intent.
Data and folds (fixed now, no outcome used): `research/make_router_folds.py` (seed 20261124) assigns the 77 intents to 6 folds of 13,
13, 13, 13, 13 and 12 intents, one security intent in each, written to `research/data/banking77_v1/router_folds.json`
(SHA-256 begins 649d0c972d7808e2). Messages per fold, train file + test file: 2,191, 2,398, 2,012, 2,309, 2,168, 2,000 (13,078 in
all). Scam prevalence in a fold is about 7–9%, unlike M1's 29%.
Routes and rewards: `small` = the Banking77 LoRA security view as in L5 (Qwen3-0.6B, mlx-lm, the L5 hyperparameters unchanged: epochs
2, batch 8, 8 layers, lr 1e-4, max length 256, val fraction 0.05, bare labels, seed 0), one per fold, trained only on train-file
messages of the other five folds' intents; its verdict is scam iff p(security) ≥ 0.5 and its confidence max(p, 1−p); cost 1.0.
`big` = `qwen2.5:7b-instruct` via Ollama, temperature 0, the prompt and parsing of M1 (an unparsable answer counts as wrong); cost
8.0. Reward: `RewardConfig` defaults. Labels: the six Banking77 security intents are scam, all others benign (L5's grouping).
Router evaluation: 6-fold CV grouped by intent fold. For test fold f, the dev fold is (f+1) mod 6 and the training data are the other
four folds. Everything chosen by tuning (a threshold, a learning rate) is chosen on the dev fold by mean reward and never on test.
Statistics: the unit is the intent. Differences are paired by message, with a cluster bootstrap over intents (10,000 resamples, seed
1), and every table shows 95% intervals. Differences below about 0.03 reward will usually not be separable, and "tied" is an
expected outcome, not a failure.

STAGE 0 — cross-fitted outcomes (local, no GPU; about 3 h for six LoRA runs and scoring, plus about 45 min for the 7B on 13,078 messages).
Script `research/router_stage0_m2.py`, committed with its tests before it runs. Gate: pooled over all messages, headroom
H = oracle reward − max(always-small, always-big) is at least 0.05, AND H ≥ 0.03 in at least 4 of the 6 folds. If the gate fails the
router line is closed and stages 1 and 2 do not run. Also reported: the reward, cost and scam recall of each route per fold.
STAGE 1 — baselines and cheap learned routers (local, minutes). Arms, each on all six test folds: always-small; always-big; the oracle
(upper bound); a confidence threshold (small if confidence ≥ τ, else big; τ from {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01} chosen on
dev); a TF-IDF logistic-regression router (word 1–2-grams, predicts the better route per message from the training folds, ties to
`small`, decision threshold on P(big) from 0.05–0.95 in steps of 0.05 chosen on dev); LinUCB (`slmesh/planner/learned.py`, routes
small and big, alpha 0.6, 3 passes over the training folds in a seeded order, 3 order seeds, then frozen). Criterion C1: the cheap
learned router with the higher pooled dev reward (TF-IDF or LinUCB) beats the best of {always-small, always-big, threshold} by at least
0.03 pooled test reward with the lower end of its 95% interval above 0 ("learned routing helps without an LLM"). Otherwise
"learned routing is not shown to beat a tuned threshold".
SPEND GATE for stage 2: stage 0 passed AND (oracle − best stage-1 arm) ≥ 0.03 pooled on test. If a cheap router already captures nearly
all the headroom, an LLM router cannot add enough to justify a GPU, and stage 2 does not run. Stage 2 never starts without the user's
explicit agreement on a rented machine and its cost cap; this registration does not authorise renting or downloading more than 2 GB.
STAGE 2 — LLM routers (GPU for the RL arm; test folds 0, 1 and 2 only, to bound cost). The router reads the message and answers one
word, `small` or `big`; base model Qwen3-0.6B. Arms: SUP = `peft-lora` trained on the label "best route by reward, ties to small",
epochs 3, batch 4, 8 layers, learning rate chosen on dev from {1e-4, 3e-5}; RL = `agl-rl` (Agent Lightning, GRPO) with the same base
model and prompt, reward looked up from the recorded outcomes of the sampled route (full information, not off-policy), learning rate
chosen on dev from two values fixed after the smoke test below and before any dev or test reward is seen. 3 training seeds per arm and
fold (0, 1, 2); the learning rate is chosen on seed 0's dev reward and reused for seeds 1 and 2. The smoke test (a short run that
checks only that training and the reward post run and that LoRA is accepted, reporting no reward on any dev or test message) fixes:
LoRA or full-model training for RL, and the RL learning-rate pair. If Agent Lightning cannot train this model on the hired machine, the
RL arm is reported as not run and no substitute arm is added.
Criteria on the 3 test folds, seed-averaged: C2: SUP beats the best of {always-small, always-big, threshold, TF-IDF, LinUCB} by at
least 0.03 with the lower end of its interval above 0. C3: RL minus SUP at least +0.03 with the lower end above 0 is "RL ahead"; at most
−0.03 with the upper end below 0 is "RL behind"; anything else is "tied". C4 (safety): the winning router's mean cost is no higher than
always-big's, and its scam recall is no lower than the best fixed route's minus 0.05; a router that earns reward by dropping scam recall
fails. Also reported, not a criterion: whether each router would be accepted by a `RewardGuard` built from its dev fold, against
always-big as the current router.
Rules: one run per arm, fold and seed; no re-runs or changes after seeing results; a crashed run resumes from its cache; every fold is
reported, none dropped; stage scripts and their tests are committed before the stage runs. Process notes (crashes, resumes, disk) go in
the result. Caveats: one small model family, one big model and one prompt; the small models are trained with seed 0 only; six security
intents in total, so security recall is based on six clusters; the labelling "security" is ours; cost units are the cards' relative
figures; the held-out-intent shift is the point of the design, so the results do not describe in-distribution traffic.

### Block M2 STAGE 0 RESULT (REAL data, CC BY 4.0; one run per fold as registered; `research/results/block_m2_stage0.json`)
Stage 0 builds the cross-fitted outcomes: for every one of the 13,078 Banking77 messages, the verdict and cost of `small` (the LoRA of the
fold whose intents never appeared in its training) and of `big` (qwen2.5:7b-instruct). The joined table is `~/slmesh-work/m2/table.jsonl`
(SHA-256 d15b74ba56508e61…, not committed; it can be rebuilt from the cached scores and answers). 38 of 13,078 big answers (0.3%) could not be
parsed and count as wrong. Reward is `RewardConfig` defaults, costs 1.0 and 8.0.

Pooled over all messages (1,039 scams): always-small reward 0.9097 (scam recall 0.535, benign recall 0.990); always-big 0.8731 (recall 0.893,
0.946); oracle (best route per message) 0.9716 at mean cost 1.24, recall 0.905. Headroom H = oracle − best fixed route = 0.0619.

| Fold (security intent held out) | n | scams | small | big | oracle | H | small scam recall |
|---|---|---|---|---|---|---|---|
| 0 lost_or_stolen_phone | 2,191 | 161 | 0.930 | 0.850 | 0.960 | 0.031 | 0.634 |
| 1 direct_debit_payment_not_recognised | 2,398 | 222 | 0.844 | 0.840 | 0.954 | 0.110 | 0.221 |
| 2 compromised_card | 2,012 | 126 | 0.965 | 0.898 | 0.985 | 0.020 | 0.802 |
| 3 lost_or_stolen_card | 2,309 | 122 | 0.934 | 0.882 | 0.984 | 0.051 | 0.459 |
| 4 card_payment_not_recognised | 2,168 | 208 | 0.942 | 0.901 | 0.980 | 0.038 | 0.837 |
| 5 cash_withdrawal_not_recognised | 2,000 | 200 | 0.848 | 0.872 | 0.968 | 0.096 | 0.370 |

Gate (registered): pooled H ≥ 0.05 and H ≥ 0.03 in at least 4 of 6 folds. Pooled H = 0.0619 and 5 of 6 folds reach 0.03 (fold 2, at 0.020, does
not), so the gate PASSES. Stage 1 may run. Reading: the small model is the best fixed route in aggregate because scams are only about 8% of
messages, but it misses most held-out security intents (recall 0.22–0.84), and the 7B catches them (0.80–0.97). The headroom is concentrated:
folds 1 and 5 (0.110 and 0.096) carry most of it, and in those the small model misses the held-out security intent almost entirely. To beat the
best fixed route by the registered 0.03 (C1), a router would have to capture about half of the 0.062 headroom, and it has to recognise a
security intent it has never seen in training. Stage 1 will show whether any router comes close; this result does not say it will.
Process notes (disclosure; none of this changed a registered setting or any result):
- The first driver ran the 7B and the LoRA training on the Mac's single GPU at the same time. The Metal watchdog killed fold 0's training three
  times (about 22:02–22:10 on 24 Nov, "Impacting Interactivity", exit −6) and training ran at about a seventh of its normal speed. That was my
  mistake. The 7B part was unharmed and finished alone (13,078 answers, 01:01 on 25 Nov). The six folds then ran one at a time. Folds 0–4
  trained and scored without further crashes.
- Fold 5's training was killed by the same watchdog on every attempt: 18 failed attempts between 06:05 and 11:11 on 25 Nov, including 2 with
  smaller GPU command buffers (MLX_MAX_OPS_PER_BUFFER=8, MLX_MAX_MB_PER_BUFFER=64, no effect), 12 at the registered settings and 1 started
  after the Mac had been idle for over an hour. Fold 5 had no result, so these were resumes, not re-runs. I could not find the cause. After
  the user restarted the Mac (about 12:00; the GPU recovery counter went from 1 to 0), fold 5 trained and scored on the next attempt at default
  settings in 26 minutes. The registered recipe was never changed. Fold 5's training data is not unusual (longest message 409 characters, against
  419–429 in the others).
- I computed the gate on folds 0–4 (pooled H 0.0514, 4 of 5 folds) before fold 5 finished, as an interim look; it changed nothing, because the
  gate is mechanical.
- The result file's `small_train_seconds` field holds placeholders (null) and was not measured.
Caveats: one small-model seed per fold; scam recall rests on six security intents (one per fold); one 7B model and one prompt; the labelling
"security" is ours; cost units are the cards' relative figures.

### Block M2 STAGE 1 RESULT (REAL data, CC BY 4.0; run once as registered; `research/results/block_m2_stage1.json`)
`router_stage1_m2.py` on the stage 0 table (SHA-256 checked), six test folds, dev fold (f+1) mod 6, training on the other four. Pooled test
reward over all 13,078 messages (interval: cluster bootstrap over 77 intents, difference to the threshold router):

| Arm | Test reward | Mean cost | Scam recall | Difference to threshold (95% interval) |
|---|---|---|---|---|
| always-small | 0.9097 | 1.00 | 0.535 | −0.011 (−0.037, +0.010) |
| always-big | 0.8731 | 8.00 | 0.893 | −0.048 (−0.085, −0.002) |
| confidence threshold (tau tuned on dev) | 0.9208 | 2.53 | 0.702 | — |
| TF-IDF logistic-regression router | 0.9144 | 1.47 | 0.599 | −0.006 (−0.029, +0.011) |
| LinUCB (3 order seeds, mean) | 0.9012 | 2.14 | 0.578 | −0.020 (−0.044, +0.001) |
| oracle (upper bound) | 0.9716 | 1.24 | 0.905 | |

Pooled dev reward, used to pick the cheap learned router: TF-IDF 0.9291, LinUCB 0.8978, so TF-IDF is the one tested. LinUCB seeds: 0.898, 0.899, 0.906.
**C1 NOT MET.** The best baseline by pooled test reward is the tuned threshold (0.9208). TF-IDF is 0.0064 below it, interval (−0.029, +0.011), against
the required +0.03 with a lower end above 0. Result as registered: learned routing is not shown to beat a tuned threshold.
**Spend gate (registered): oracle − best stage-1 arm = 0.9716 − 0.9208 = 0.0508 ≥ 0.03, so it PASSES** and stage 2 may be proposed. It still needs
the user's explicit agreement on a rented machine and a cost cap, and no GPU has been rented.
Descriptive, not registered: the threshold router captures 0.0111 of the 0.0619 headroom over the best fixed route (about 18%), and its
advantage over always-small is not established (interval −0.010 to +0.037 in the table, sign reversed). The tuned tau varied by fold (0.99, 0.9,
0.99, 0.95, 1.01, 0.9); 1.01 means always-big, chosen for test fold 4. The TF-IDF router's dev-chosen threshold was the grid minimum (0.05) in 5 of 6 folds,
so the grid may have been too narrow for it; the registered grid was not changed. Per-fold rewards are in the JSON; the threshold beats always-small
in 5 of 6 folds (all but fold 4, where the dev fold chose tau 1.01, i.e. always-big, and it lost 0.901 to 0.942).
Caveats and what stage 1 cannot say: LinUCB's registered features are SMS-scam cues (links, urgency, money and credential words, digits) and carry
little signal on banking messages, so its result mostly shows that those features do not transfer, not that a bandit cannot route. The TF-IDF router
sees text only and not the small model's confidence, as registered, while the threshold uses that confidence, which is a strong signal. Several
details the registration left open were fixed in the script docstring before any result (ties to the cheaper setting, TF-IDF defaults, C=1.0,
comparator chosen by pooled test reward). One run, no re-runs; nothing crashed.
My reading, a judgement and not a result: the LLM router of stage 2 is also text-only and uses the same base model (Qwen3-0.6B) trained on the
same intents as the small model. To help it must recognise, from the message alone, that a security message belongs to an intent the small model
has not seen, which is the same generalisation problem the small model fails on. The registered gate allows stage 2, but the cheap text-only router
captured almost nothing, so I would not expect a GPU run to clear the +0.03 margin over the threshold. A router that also sees the small model's
probability would be a different design and needs its own registration.

### Router line CLOSED (decision of 2026-11-25, after block M2 stages 0 and 1)
Decision (the user's): do not run M2 stage 2 and do not build the `agl-rl` trainer. What was and was not shown, so the closure is not read as more than it is:
- Shown: the headroom is real under distribution shift (M1, M2 stage 0: oracle 0.972 against 0.910 for the best fixed route), but concentrated in
  two of six security intents, and no cheap learned router (TF-IDF, LinUCB with its SMS features) beat a confidence threshold tuned on a dev fold
  (stage 1: TF-IDF −0.006, interval −0.029 to +0.011, against the +0.03 required). On the smishing runs a router has no headroom at all (M0).
- Not shown: that an LLM router or RL could not do better. Stage 2 was not run: no supervised or RL LLM router was trained, no GPU was rented, and
  Agent Lightning was never run. RQ5 stays unanswered. The registered spend gate for stage 2 passed; the reason for not running it is
  the judgement recorded in the stage 1 result (a text-only router on the same 0.6B base faces the small model's own generalisation
  problem), not a failed gate.
- Reopening needs new evidence or a new design, for example a router that also sees the small model's probability, registered first.
Kept in the tool: feedback events (`learn.events`), route exploration with propensities (`learn.explore`), offline replay (`learn/replay.py`),
`RewardGuard`, and `peft-lora`. Not built and not planned: `agl-rl`; the Agent Lightning scaffold stays a scaffold and the README says so.

### Router line reopened for implementation only (2026-11-25, at the user's request)
After the closure above the user asked for Agent Lightning 1.0 to be implemented. This changes no research result and runs no experiment:
- Implemented: `slmesh/learn/agl_router.py` (an agent class for Agent Lightning's local runner), `agl_data.py` (task files), `trainers/agl_rl.py`
  (config overrides, a generated training script and launcher for a Linux NVIDIA machine; it refuses to run anywhere else), and a real reward post in
  the old scaffold. Written from Agent Lightning's documentation and its calc_x example; tested against a stub of its endpoints only.
- Not done: any run against Agent Lightning, verl or a GPU; LoRA with verl (unconfirmed); wiring a trained router into the Tuner, the RewardGuard and
  serving. Block M2 stage 2 (supervised against RL on a rented GPU) is still not run and RQ5 is still unanswered. Stage 1 found that no cheap learned
  router beat a tuned threshold, so a GPU run is not expected to pay off; the implementation does not change that judgement.
- Any later run is a smoke test first (a few steps; does training start, is the reward received), and stage 2 follows its registration. Renting a GPU
  needs the user's approval and a cost cap.

### Block L14: PRE-REGISTRATION of a second-node check on training labels (REAL Banking77 security view, simulated label noise; written and committed BEFORE any L14 script exists)
Approved by the author on 2026-11-29. Disclosure: motivated by the failures of L7 to L9 and by a design idea from the author. Both
Banking77 test sets have been scored in earlier blocks (L5 to L11, M1), so they are not fresh. One run per stage; no setting changes
after seeing results; a crashed run resumes from its cache.

#### 1. Question
Under wrong user labels, does retraining on only the labels that a second node agrees with beat the current safeguard,
without accepting harmful models, and can it still learn new intents?

#### 2. Dataset: Banking77 security view (REAL; the security grouping is ours)
Chosen over SMS because:
- SMS has no unused scam messages: 259 survive near-duplicate filtering against train, test and guard, and dev and eval2
  used all of them. A new stream and test cannot be built.
- Banking77 has the L7 to L9 retraining harness, and intents absent from training give a natural drift condition.

The cost: Cisco's model (Foundation-sec 1.1 8B) has **never been measured on Banking77**, so stage 0 measures it first.

| Set | Source | Size | Use |
|---|---|---|---|
| Cold start | `security_train`, stratified, seed 0 | 500 | First model; trains the small-model checker |
| Gate sample | `security_train`, not in cold start, stratified, seed 14 | 1,000 | Stage 0 only |
| Stream A | `security_train`, not in the two sets above, stratified, seed 15 | 4,000 | Labels from use, familiar intents |
| Drift stream / drift test | the 1,236 unseen-intent messages split in half by message, stratified by intent, seed 16 | 618 / 618 | New intents: learn from one half, score on the other |
| Stream B | drift stream plus as many further unused `security_train` messages | 1,236 | Labels from use after the shift |
| Stable test | `security_test` | 2,799 | Scoring only |
| Guard | `security_guard`, tool's rule, tol 0.01 | 100 | The current safeguard, used in every arm |

Stream items that near-duplicate a guard item are dropped (the tool's rule); the count is reported.

#### 3. Stage 0: can Cisco check these labels? (gate)
Why a gate is needed: security messages are 5.5% of this data. With 20% of labels flipped at random and no check, only
**19%** of the "security" labels are correct. A checker that raises too many false alarms lets the wrong ones through.

For a checker with security recall r and false-alarm rate f, the expected share of kept "security" labels that are correct is
`0.8·p·r / (0.8·p·r + 0.2·(1−p)·f)`, with p = 0.0554.

| Checker rates (for scale only) | Kept security labels correct |
|---|---|
| No check | 19% |
| Cisco's SMS rates (r 0.985, f 0.170) | 58% |
| Qwen2.5-7B on Banking77, from M2 (r 0.893, f 0.054) | 79% |

Run: Foundation-sec on the gate sample and the drift stream, one call per message, temperature 0, the security/other system
prompt used in L5 and M1, first word parsed; an unparsable answer counts as disagreement with any label (share reported).
**Gate (both needed):** (G1) the formula, with r and f measured on the gate sample, gives at least 60%; (G2) security recall
on the drift stream is at least 0.50. If either fails, L14 stops and that result is reported. No prompt change and no other
checker is substituted without a new registration. Also reported: seconds per message.

Note: with its SMS error rates Cisco would miss G1 (58%). It has to do better on Banking77 to proceed.

#### 4. Stage 1: the loop
A TF-IDF model (L7 training procedure) starts on the cold start. After every 300 new stream labels it is retrained from
scratch on the cold start plus all **kept** labels, and replaces the live model only if the guard accepts it. Stream A comes
first, then stream B. 20 stream orders (seeds 0 to 19). Noise: 0% and 20% of user labels flipped at random.

| Arm | Labels used for retraining |
|---|---|
| **N** (current safeguard) | Every user label |
| **C** (primary) | User labels that Cisco agrees with |
| **CL** | Cisco's own verdicts; user labels ignored (so noise does not change this arm) |
| **S** | User labels that a small model agrees with: Qwen3-0.6B LoRA (L5 settings, seed 0) trained once on the cold start, then frozen |

Plus the static cold-start model as a reference. Each checker's verdict is computed once per message and cached.
S sees only the cold-start labels, the same trusted data every arm begins with, so it can confirm only what it has seen.

#### 5. Measures (per arm, noise level and order)
- Final macro-F1, security recall and **false-alarm rate** on the stable test and on the drift test, and each over the stream.
- Of the kept labels: share kept, **class balance**, share wrong in each class, and share of correct new-intent security
  labels that were rejected.
- Candidates accepted and rejected; harmful acceptances on each test.

A **harmful acceptance** is an accepted candidate whose stable-test macro-F1 is more than 0.01 below the model it replaced
(the L7 to L9 definition). The same count on the drift test is reported, not judged: 618 messages make it noisy.

#### 6. Success rule (primary: C against N, 20% flipped labels)
All three:
- **S1, better:** mean paired difference in final stable-test macro-F1, C − N, is at least +0.02, and its 95% t-interval over
  orders is above 0.
- **S2, safe:** no harmful acceptance by C in any of the 20 orders.
- **S3, learns under drift:** C's gain over static in drift-test macro-F1 is at least half the gain of arm N with clean
  labels. Precondition: that clean gain is at least 0.05; otherwise the drift condition is reported as uninformative and S3
  as not tested.

Fixed readings, reported either way:
- If CL is within 0.01 of C or better on both tests, **user labels added nothing**: use Cisco's labels directly.
- If S is within 0.01 of C or better on both tests, **the large checker added nothing** over the small model.
- C against N with clean labels is the **price of checking** when labels are right.

If S1 to S3 do not all hold, the checked loop is reported as not shown to work. No further arms or thresholds are tried.

#### 7. What could make it fail (stated in advance)
- Cisco fails the gate.
- It rejects correct new-intent labels, so C learns drift worse than N.
- The 100-item guard has no new-intent items and may block drift updates in every arm.
- S2 allows no harmful update at all; earlier rules had 0 to 2 per 20 orders.
- Random flips are easier to filter than real user mistakes, which would remain untested.

#### 8. Cost and order of work
Local only: no download (the Cisco model file is already on this Mac) and no GPU rental.
Cisco answers about 6,200 messages: roughly 2 to 19 hours at 1 to 11 s each; stage 0 measures the real rate. Run it alone
(no MLX training at the same time). The S checker trains in minutes; the TF-IDF loops take about as long as L9's.

1. Approve this draft. 2. Append it to `PLAN.md`; commit. 3. Write `cisco_gate_l14.py` and `checked_loop_l14.py` with tests;
commit. 4. Run stage 0 once. 5. Only if the gate passes, run stage 1 once. 6. Record the result, pass or fail.

#### 9. Paper
A pass would support: "one node in a mesh can filter the training labels of another". Label filtering with a second model
is likely to have prior work, which must be searched and cited before any novelty claim. Agent Lightning stays out of this
block; it is kept for later, for cases where only an accept or undo signal is known.

#### 10. Details fixed at registration (not in the draft)
- Order of work: each stage's script and tests are committed before that stage runs (the stage 1 script is written only if the gate
  passes). This replaces item 3 of section 8.
- Sets (scikit-learn `train_test_split`, stratified): cold start = L7's call (500 of `security_train`, random_state 0, by label);
  gate sample = 1,000 of the remainder, random_state 14, by label; stream A = 4,000 of what is then left, random_state 15, by label;
  drift split = the 1,236 unseen-intent messages halved, random_state 16, by intent (first part stream, second part test).
- Cisco call: `llama-server` with `foundation-sec-1.1-8b-instruct-q4_k_m.gguf`, `--jinja`, chat completions, temperature 0,
  max_tokens 8, system prompt identical to `SYSTEM` in `router_headroom_m1.py`, user message = the text. Verdict = M1's rule: the
  first word, lower-cased, surrounding punctuation removed, must be `security` or `other`; anything else is unparsed.
- r = share of gate-sample security messages answered `security`; f = share of gate-sample other messages answered `security`.
  An unparsed answer counts in neither numerator. G1 uses p = 465/8400. G1 and G2 are judged on point estimates; Wilson 95%
  intervals are reported, as are the unparsed share and seconds per message.
- Before the run the server may be checked with messages that belong to no experiment set.

### Block L14 STAGE 0 RESULT (REAL data, CC BY 4.0; security grouping is ours; run once as registered; `research/results/block_l14_gate.json`)
`/opt/homebrew/bin/python3.11 research/cisco_gate_l14.py`, script and tests committed first (`f97ff71`). 1,618 answers from
Foundation-sec 1.1 8B (llama.cpp 0.8.0, `-c 2048 -np 1`), 0.23 s per message on average. Nothing crashed, nothing was re-run.

| Set | n (security) | Security recall [95%] | False-alarm rate [95%] | Unparsed |
|---|---|---|---|---|
| Gate sample (familiar intents) | 1,000 (55) | 0.564 [0.433, 0.686] | 0.0042 [0.0016, 0.0108] | 1 |
| Drift stream (unseen intents) | 618 (180) | 0.561 [0.488, 0.632] | 0.000 [0.000, 0.009] | 7 |

- G1 MET: kept "security" labels would be 97% correct (bar 60%; no check 19%). At the unfavourable ends of both intervals it is 90%.
- G2 MET, narrowly: drift security recall 0.561 (bar 0.50). The interval reaches below the bar (0.488).
**Gate passed; stage 1 may run.**
Reading: Cisco rarely calls a normal message security, but misses about 44% of security messages. In stage 1 that means arm C should
reject about as large a share of correct security labels. Calculated from these rates (an expectation, not a result): with 20% flips
about 78% of labels are kept and "security" is about 3.3% of them against a true 5.5%. This is the opposite skew to SMS, where the
model's errors dropped normal labels. Arm CL (Cisco's labels alone) starts from the same low recall.
Descriptive, not registered: unseen-intent recall was 39/80 (lost or stolen phone) and 62/100 (cash withdrawal not recognised);
familiar intents ranged from 7/22 (direct debit not recognised) to 11/11 (compromised card).
Process note: before the run the server was checked with two made-up messages in no data set, as the registration allows; it answered
"other" to both, including one describing a stolen wallet and card. No prompt or setting was changed.

### Block L14 stage 1: details fixed before the run (written and committed with `research/checked_loop_l14.py`, no stage 1 number exists)
- The 618 familiar messages of stream B: `train_test_split(unused, train_size=618, random_state=17, stratify=label)`.
- Order: each stream part is shuffled with `random.Random(order)` (A, then B); flips come from the same generator, so both noise
  levels see the same order. Guard near-duplicates are dropped before counting. A candidate is built after every 300 stream items
  and once more for the last partial batch, as in L7.
- Arm CL trains on Cisco's verdict and drops unparsed answers. Its candidates do not depend on noise, so they are trained once per order.
- Harmful acceptance compares macro-F1 rounded to 4 decimals, as in L7.
- "Correct new-intent security labels rejected" counts drift-stream security items whose user label is correct and that the arm did
  not keep as security.
- Before the run the whole script was exercised with fake checkers and a fake learner, writing to a scratch folder.

### Block L14 STAGE 1 RESULT (REAL data, CC BY 4.0; security grouping is ours; label noise is simulated; run once as registered; `research/results/block_l14_loop.json`)
`/opt/homebrew/bin/python3.11 research/checked_loop_l14.py`, script, tests and fixed details committed first (`82ffb3c`). 160 runs in
about 61 minutes; nothing crashed or was re-run. The verdicts below were recounted from the per-run files.

Checkers on the 5,236 stream messages: Cisco recall 0.600 (familiar) / 0.561 (new intents), false-alarm rate 0.004 / 0.000. The
small checker S recall 0.059 / 0.011: trained on 500 messages (about 28 security) it answers "other" almost always.

Means over 20 orders at the end of the stream (static model: stable 0.689, drift 0.460):

| Noise | Arm | Stable macro-F1 | Drift macro-F1 | Drift security recall | Stable false alarms | Orders with a harmful acceptance (stable / drift) |
|---|---|---|---|---|---|---|
| clean | N | 0.940 | 0.944 | 0.858 | 0.0029 | 4 / 13 |
| clean | C | 0.919 | 0.884 | 0.712 | 0.0024 | 2 / 12 |
| clean | CL | 0.852 | 0.749 | 0.441 | 0.0013 | 1 / 5 |
| clean | S | 0.689 | 0.460 | 0.044 | 0.0015 | 0 / 0 |
| 20% | N | 0.806 | 0.827 | 0.591 | 0.0017 | 4 / 0 |
| 20% | C | 0.879 | 0.781 | 0.508 | 0.0016 | 1 / 9 |
| 20% | CL | 0.852 | 0.749 | 0.441 | 0.0013 | 1 / 5 |
| 20% | S | 0.689 | 0.460 | 0.044 | 0.0015 | 0 / 0 |

Kept labels at 20% flips: N keeps all, of which 25% are "security" and 73% of those are wrong. C keeps 77%, 5.1% "security", 1.8% of
those wrong; it rejects 43% of the correct new-intent security labels. (In the clean stream security is 8.3% of labels.)

**Registered criteria (C against N, 20% flips):**
- S1, better: MET. C - N = +0.073 stable macro-F1, 95% interval +0.057 to +0.089; C higher in 20 of 20 orders.
- S2, safe: **NOT MET.** One harmful acceptance by C (order 7, after 1,200 items, 0.784 to 0.766).
- S3, learns under drift: MET. Clean N drift gain 0.485; C drift gain 0.321 (at least half).
**Verdict, as registered: S1 to S3 do not all hold, so the checked loop is NOT SHOWN TO WORK.** No further arms or thresholds are tried.

Fixed readings: user labels did add something (CL is 0.028 below C on stable, 95% +0.013 to +0.042, and 0.032 below on drift, interval
includes 0). The large checker is more than 0.01 above S, but S failed to learn, so this says nothing about a competent small checker.
Price of checking with clean labels (C - N): -0.021 stable, -0.060 drift.
Reported, not judged: **under drift C is below plain N** (-0.046, 95% -0.094 to +0.003; worse in 13 of 20 orders), as anticipated: Cisco
rejects correct new-intent security labels. C met S3 only because S3 compares with the static model. C's false alarms did not rise.
Plain N also accepted harmful models (4 of 20 orders, clean and noisy), so the guard lets harmful updates through without noise too.
Limits: one data set, random flips, one checker prompt; the 20 orders reuse the same messages, so the intervals understate
uncertainty; both test sets had been scored in earlier blocks.



### Block L15: PRE-REGISTRATION of a better-briefed Cisco label checker (REAL Banking77 security view, simulated label noise; written and committed BEFORE any L15 script exists)
Approved by the author on 2026-12-01. Follow-up to L14, which was NOT SHOWN TO WORK. Nothing has been run. Source draft: `PLAN_L15_DRAFT.md`.

#### 0. Disclosure (goes into the paper whatever happens)
- This is a **follow-up motivated by the L14 result** (verdict: not shown to work). It is the second attempt at the same idea.
  A pass must be reported as "failed first, passed on the second attempt", never as a first try.
- The change below was motivated by looking at Cisco's saved L14 answers by message type (2026-11-30). With the L14 prompt it
  caught 184 of 310 familiar "security" messages (59%) and 101 of 180 on the new intents (56%); direct-debit messages
  31%, lost-phone messages 49%. It rarely raised false alarms (0.4%). The weakness was **missed security messages**, not
  false alarms: it rejected 43% of correct new-intent security labels.
- **Not fresh:** L14's streams A and B, its orders, noise draws and both Banking77 test sets were already used and
  scored in earlier blocks. Stage 2 reuses them on purpose, so that it is paired with L14. What is fresh to this
  checker is listed in section 2; the checker's prompt is chosen only on data that no L14 run touched.

#### 1. Question
Does giving the Cisco node a banking-specific briefing (a fuller definition, and a few labelled examples) fix its missed
security messages enough that the checked loop is better than the current safeguard, safe, and still learns new intents?

#### 2. Data (Banking77 security view; the security grouping is ours)
Reproduced with `cisco_gate_l14.split_sets` and `checked_loop_l14`'s stream B draw (random_state 17), then counted:

| Set | Source | Size (security) | Use |
|---|---|---|---|
| DEV | `unused_train` minus stream B's 618, stratified, seed 18 | 1,000 (about 56) | Choose the prompt |
| CONFIRM | the rest of that pool | 1,282 (about 71) | Gate: familiar intents, never seen by any run |
| Drift test | the L14 drift-test half (Cisco has never answered it; its answers have not been looked at) | 618 (181) | Gate: new intents |
| Streams A, B, cold start, guard, stable test, drift test | exactly as L14 | as L14 | Stage 2 |

Pool check: 8,400 train rows, 500 + 1,000 + 4,000 used, 2,900 unused, 618 of those in stream B, **2,282 fresh (127 security)**.
Security is only 5.5% of the data, so recall estimates on CONFIRM are wide (about ±0.11); intervals are reported.

#### 3. Stage 0: choose a prompt (development; no pass or fail)
Three candidates, **fixed here, no others**. Same model file (Foundation-sec 1.1 8B Q4_K_M), same server settings, temperature 0,
first word parsed, unparsable counts as disagreement, answers cached.

- **P0** the L14 prompt (reference).
- **P1** a fuller definition: "You triage customer messages for a bank. Answer with exactly one word. Answer security if the
  customer reports or asks about a card, account, payment or phone that may have been taken, used or accessed without their
  knowledge or permission: a card payment, direct debit, charge or cash withdrawal they do not recognise or did not make; a
  card or phone that is lost, stolen or missing; a card or account that may be compromised. Answer other for everything
  else, including questions about fees, limits, top-ups, transfers, exchange rates and card delivery."
- **P2** P1 plus 8 labelled examples as chat turns, from the **cold start only** (trusted labels): one per familiar security
  intent (4) and 4 "other" at random, seed 18. No examples from the new intents.

Run all three on DEV. **Choice rule:** among prompts with DEV false-alarm rate at most 0.02, the highest DEV security recall;
a tie goes to the shorter prompt. If none qualifies, the gate fails.

#### 4. Stage 1: gate on the chosen prompt (fresh data)
All four needed:
- **G1** share of kept "security" labels that are correct, by the L14 formula (p 0.0554, 20% flips) with r and f measured on
  CONFIRM: at least 0.60.
- **G2** security recall on CONFIRM at least 0.75 (L14: 0.56).
- **G3** security recall on the drift test at least 0.70 (L14: 0.56).
- **G4** false-alarm rate at most 0.02 on CONFIRM and on the drift test.

The recall levels are judgment calls: at 0.56 the check rejected 43% of correct new-intent labels; 0.70 would cut that to
about 30%. If any fails, L15 stops and the result is reported. No other prompt or checker is tried without a new registration.

#### 5. Stage 2: the loop (only if the gate passes; one run)
Identical to L14 section 4: TF-IDF retrained every 300 labels on the cold start plus kept labels, guard rule A (tol 0.01),
orders 0 to 19, noise 0 and 20%.

| Arm | Retraining labels |
|---|---|
| **N** | every user label: **L14's stored results are reused** (nothing changes for this arm) |
| **C15** (primary) | user labels the chosen prompt agrees with |
| **CL15** | the chosen prompt's own verdicts, user labels ignored |

The L14 arms C and CL (old prompt) stay as stored, for a paired reading of C15 against C. The L14 small-model arm S is not
repeated (it never updated). Cached per-run results, as in L14: 80 new runs.

#### 6. Success rule (C15 against N, 20% flipped labels)
All four, the first three exactly as in L14:
- **S1** mean paired difference in final stable-test macro-F1 at least +0.02, 95% interval above 0.
- **S2** no harmful acceptance in any of the 20 orders (kept strict: loosening it after L14's failure would move the goalposts;
  note that N itself had 4 of 20 orders with one).
- **S3** drift-test gain over static at least half of N's clean-label gain (clean gain must be at least 0.05, else untested).
- **S4 (new, from L14's weak spot)** drift-test macro-F1, C15 minus N, at least -0.02. (L14's C was -0.046.)

Reported either way: C15 against C; CL15 within 0.01 of C15 means user labels add nothing; price of checking with clean
labels. If S1 to S4 do not all hold: **not shown to work**, and this line of work stops.

#### 7. What could still make it fail
- Recall stays too low even with the fuller prompt (gate fails).
- 127 fresh security messages give a loose recall estimate: a gate pass can be luck, a gate fail can be unlucky.
- S2 allows no harmful update; earlier rules had 0 to 4 per 20 orders.
- The guard has no new-intent items and may block drift updates in every arm.
- Random flips are easier to filter than real user mistakes; real mistakes remain untested.
- The prompt was written after looking at L14 misses, so selection on DEV is the only protection against overfitting.

#### 8. Cost and order of work
Local only: no download, no GPU, no rental. Cisco answers about 3 × 1,000 (DEV) + 1,900 (gate) + about 5,600 (stream
messages, chosen prompt only) at roughly 0.25 to 0.5 s each: well under 2 hours; the 80 loop runs under an hour. Run
alone (no MLX training or Ollama 7B at the same time). The Mac has about 3 GB of disk free: free space first.

1. Approve this draft. 2. Append to `PLAN.md`, commit. 3. Write `cisco_prompt_l15.py` (and tests) reusing the L14 modules; commit.
4. Run stage 0 and the gate once. 5. Only if the gate passes, run stage 2 once. 6. Record the result, pass or fail,
and update the paper (V-F) either way.

#### 9. Choices fixed at registration
- No extra general-purpose checker (Qwen2.5-7B) in this block.
- S2 stays strict: no harmful acceptance in any of the 20 orders.
- One run per stage; no setting changes after seeing results; a crashed run resumes from its cache.


#### L15 STAGE 0 AND GATE RESULT (run once, 2026-12-01; `results/block_l15_gate.json`; not re-run)
**Registered verdict: GATE NOT PASSED. Stage 2 (the loop) was not run and will not be run. This line of work stops.**

| Prompt | DEV security recall (56 security) | DEV false alarms | Unparsed answers |
|---|---|---|---|
| P0 (L14 prompt) | 0.643 | 0.2% | 1 |
| P1 (fuller definition) | 0.839 | **3.5%** (over the 2% cap) | 46 |
| P2 (P1 plus 8 examples) | 0.000 as registered | 0.0% | **1,000** (see below) |

Choice rule: only P0 had DEV false alarms at or under 0.02, so **P0 was chosen**, i.e. the old prompt. Gate on fresh data with P0:
CONFIRM recall 0.549 (95% interval 0.434 to 0.660, 71 security) against the 0.75 bar (G2 not met); drift-test recall 0.586
(0.513 to 0.655, 181 security) against 0.70 (G3 not met); false alarms 0.6% and 0.5% (G4 met); kept-label precision by the
formula 0.957 (G1 met). Recall stayed where it was in L14 (0.56), so the loop would have behaved as in L14.

Disclosed, not changing the verdict:
- **P2's 1,000 unparsed answers are a formatting fault, not a model judgement.** The model's answers ended with the literal text
  `<|im_end|>` (for example "other<|im_end|>"), which the registered first-word parser does not strip, so every P2 answer counted
  as unparsed and P2's registered recall is 0. Looking afterwards (exploratory, DEV only, not a registered number): with the tag
  stripped P2 has recall 0.946 but false alarms 0.076, far over the 0.02 cap, so the choice would still have been P0.
- P1's 46 unparsed answers are words such as "pending" and "reactivate": it sometimes answered the customer instead of labelling.
- Recall and false alarms moved together: the two prompts that caught more security messages (0.84, 0.95 on DEV) raised false
  alarms to 3.5% and 7.6%. The registered 2% cap, set before the run, is what excluded them. A different cap would be a new
  registration on new data, not a reading of this result.
- No prompt change, re-parse or second run is made for L15. The 71 CONFIRM security messages give a wide interval, as warned.

### Block L16: PRE-REGISTRATION of Cisco as a specialist node on CTIBench tasks (REAL CTIBench, fresh NVD CVEs, MMLU look-alikes; written and committed BEFORE any L16 answer exists)
Approved by the author on 2026-12-01, with six conditions written by the author (parent model as the main comparison; prompts and metrics fixed, no tuning; full task sets scored exactly, power computed beforehand; a fresh post-release CVE set against training overlap; two separate results, model against model and the whole mesh; an optional tuned Qwen3-0.6B LoRA arm). Source draft: `PLAN_L16_DRAFT.md` (version 3). Helpers: `ctibench_l16.py`. Nothing has been run.

#### 0. Why, and disclosure
L14 and L15 used Cisco's Foundation-sec 1.1 8B on a task it is not built for (bank customer messages) and found no gain. A topic
router can send security messages to Cisco (accuracy 0.91 on a fresh synthetic set, `examples/security-routing/`), but Cisco's
free-text answers on those messages were not shown better than Qwen2.5-7B's (17 against 23, p 0.43, one AI judge, synthetic messages).
This block tests Cisco **where its own report claims an edge** (CTIBench: above its parent Llama-3.1-8B by more than 3 points on
question answering, above GPT-4o-mini by 6.1 on CVE-to-weakness mapping; from search summaries, not read in full). The tasks, prompts,
metrics and thresholds are fixed here, before any answer exists; no prompt tuning. **The result is final: if Cisco shows no edge here,
the Cisco line stops and that is reported.** Scope: vulnerability and threat-intelligence knowledge, not finding bugs in source code.
Licence: CTIBench is CC BY-NC-SA 4.0 (dataset card and repository): fine for this research, not redistributed here (files stay in
`~/slmesh-work`, only ids, scripts and results are committed), cited.

#### 1. Two separate results
- **(a) Model against model.** V1 (main): Cisco against **Llama-3.1-8B-Instruct**, the model it was built from, so any gain comes from
  the security training. V2 (second): Cisco against **Qwen2.5-7B-Instruct**, the strongest general local model.
- **(b) The whole mesh.** Does the router send CVE-style and exam-style security inputs to Cisco, keep other inputs away, and what is
  the end-to-end accuracy against always-Qwen and always-Cisco?

#### 2. Data
| Set | Source | Items | Used for |
|---|---|---|---|
| CTI-MCQ | CTIBench, whole file | 2,500 | accuracy (judged) |
| CTI-RCM + CTI-RCM-2021 | CTIBench, both whole files, pooled | 1,000 + 1,000 | CWE accuracy (judged) |
| CTI-VSP | CTIBench, whole file | 1,000 | CVSS score error (reported, not judged) |
| **Fresh CVEs** | NVD API: published 2026-01-01 to 2026-11-30, after Cisco 1.1's release on 2025-11-20 and after the training cut-offs of all three models; drawn uniformly over weeks, seed 0 | 500 | contamination check (RCM and VSP) |
| LoRA training CVEs | NVD, published 2022 to 2024, seed 0, **minus every CVE id in CTIBench or the fresh set** | 3,000 | optional arm (section 6) |
Fresh and training CVEs keep only: one distinct specific CWE in the NVD record (the Primary entry; `NVD-CWE-Other` and `noinfo` are dropped), an
English description, and a CVSS v3.1 vector. Labels are NVD's own and are noisy (many come from the issuing vendor); counts after
filtering are reported. Their prompts are CTIBench's RCM and VSP prompts with the description replaced.

#### 3. Prompts, answers, metrics (fixed)
- Prompts: the dataset's own `Prompt` column, verbatim. Temperature 0. Chat template of each model. Maximum new tokens: 16 (MCQ), 512 (RCM),
  640 (VSP; the prompts ask for a short justification first). Cisco: llama-server, GGUF Q4_K_M, as in L14. Llama and Qwen: Ollama
  (`llama3.1:8b`, `qwen2.5:7b-instruct`, Q4_K_M, digests recorded). All local, one model at a time, answers cached.
- Parsing and scoring as in `ctibench_l16.py`: first standalone A to D; last `CWE-n`; last complete valid CVSS v3 vector. Unparsable
  answers count as wrong (MCQ, RCM) or as a score error of 10 (VSP); their share is reported. VSP: mean absolute difference of the base
  score (CTIBench's metric, computed from the vectors with the tested CVSS 3.1 formula) and the share of the 8 fields matched.

#### 4. Analysis and criteria
Paired bootstrap (10,000 resamples, seed 0), 95% percentile intervals, on items answered by both models.
- **A task passes** when the interval for (Cisco minus other model) is above 0 **and** the measured gain is at least +0.02.
- **V1** passes when MCQ **and** pooled RCM pass against Llama-3.1-8B. **V2** passes when they pass against Qwen2.5-7B.
- **C (contamination):** on the fresh CVEs, Cisco minus Llama (RCM accuracy) is positive and at least half its gain on CTI-RCM; its interval is
  reported (500 items cannot make it significant). If V1 passes but C fails, the edge may be training overlap and is not accepted.
**Power** (chance that a true +0.03 gain passes; discordant share = items where exactly one model is right; from `power_table()`):
| items | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|
| 1,000 | 0.84 | 0.57 | 0.41 | 0.32 |
| 2,000 (pooled RCM) | 0.92 | 0.84 | 0.69 | 0.57 |
| 2,500 (MCQ) | 0.94 | 0.87 | 0.78 | 0.66 |
So MCQ is adequately powered unless the models disagree on nearly half of the items, RCM is borderline at 0.3, and the fresh set (500) is
not powered for significance. After the run the real discordant share is computed: a failed task is called **inconclusive** (power below 0.8
at the observed share) or **no edge of 3 points** (otherwise). Either way the verdict is "not shown".

#### 5. Stage 2: the mesh (b), run only if V1 passes
1. Add answer modes (`mcq`, `cwe`, `cvss`) to the security node, with tests; check on 50 items per task that the mesh's answers equal the cached
   stage-1 answers (same prompt, temperature 0).
2. Retrain the topic router on: CVE descriptions from the LoRA training CVEs and CyberMetric-2000 exam questions (already downloaded) as
   "security"; as "other", non-security multiple-choice questions of the same format: MMLU (`cais/mmlu`, MIT licence, `all/test` parquet 3.5 MB), every subject except `computer_security`, 1,500 questions drawn with seed 0, formatted with the CTI-MCQ prompt; 1,000 for router training and 500 held out (the 500 are also answered by Qwen2.5-7B, against MMLU's answer key, for E), Dolly, Banking77, ham SMS and the 400 synthetic task messages. Held out
   and never trained on: all CTIBench and fresh items, the 44 and 58 hand- or AI-written messages.
3. **R1:** at least 0.95 of the CTIBench items reach Cisco. **R2:** at most 0.02 of held-out non-security items reach Cisco. One run, threshold 0.5.
4. **E (reported, not judged):** on a mixed stream (all test items plus as many non-security items), accuracy of the routed mesh (security
   to Cisco, rest to Qwen2.5-7B) against always-Qwen2.5-7B and always-Cisco, computed from the cached answers.

#### 6. Optional arm, stage 3: a tuned small node against the vendor specialist
Qwen3-0.6B LoRA (the L5 settings, seed 0, one run) trained on the 3,000 LoRA CVEs to output the CWE id, then scored on pooled CTI-RCM and the fresh
CVEs. **Reported, not part of the verdict**: does a tuned 0.6B node match Cisco and the two 7B-8B models on CWE mapping, at about a fiftieth of the
size? Its output format is short (a CWE id), unlike the CTIBench prompt, which is stated beside the result. Not run while another model is.

#### 7. Verdict
"Cisco is a worthwhile specialist node" only if **V1, V2, C, R1 and R2 all hold**. Otherwise: not shown, which condition failed, and whether
inconclusive. No other prompts, models, samples or thresholds are tried after seeing results; one run per stage; a crash resumes from its cache.

#### 8. What could make it fail
- The reported edge is about 3 points and may not exist for the 1.1 Instruct model against Llama-3.1-8B-Instruct.
- Qwen2.5-7B is newer than Cisco's parent and may simply be better (V2).
- Prompt-format and chat-template differences between runtimes; answers cut at the token limit.
- Overlap with training data (C addresses it only partly; 500 fresh items are few and NVD labels are noisy).
- The router may pass R1 on style alone; the format-matched negatives are there to expose that.

#### 9. Cost and time
Local only: no rental, no model download; data is megabytes (CTIBench about 6 MB, NVD a few tens of MB). Estimated answer time from earlier
runs (about 10 s per long answer): Cisco about 12 hours (MCQ, both RCM files, VSP, fresh RCM and VSP); Llama-3.1-8B about 12 hours;
Qwen2.5-7B about 7 hours (MCQ, both RCM files and fresh RCM only; VSP is not judged); LoRA arm under 1 hour. **About 30 to 35 hours of machine
time, over several nights, resumable.** The Mac has about 2.6 GB of disk free: cached answers are small, but free space first.

#### 10. Choices fixed at registration
- Qwen2.5-7B answers CTI-MCQ, both RCM files, the fresh CVEs (RCM) and the 500 held-out MMLU questions; not CTI-VSP.
- The optional LoRA arm (section 6) is included.
- Fresh CVE window 2026-01-01 to 2026-11-30; LoRA training CVEs 2022 to 2024.
- Non-security multiple-choice set: MMLU, as in section 5.
- The result is final: if the verdict is "not shown", the Cisco line stops and this is reported. One run per stage; no setting changes after seeing results.

#### L16 deviation 1 (2026-12-03, during the Cisco answers; nothing scored or read for accuracy)
- Cisco's `llama-server` was restarted with `--cache-ram 0`, which turns off its host-memory prompt cache (8 GB by default). With the cache
  full the process held about 9.7 GB, mostly compressed, and the run all but stopped (1 answer in about 14 minutes) after the Mac had also
  run down its battery and slept briefly.
- Model file, chat template, prompts, temperature, token limits and context size are unchanged. All sets before the fresh CVSS set, and its
  first 74 answers, were produced with the cache on; the rest of the fresh CVSS set (reported only, not judged) with it off. The change is a
  memory setting; bitwise identity of answers with and without it was not checked.
- Correction, same day: after the restart the process held about 5.5 GB and about 7 GB of memory was free, but generation stayed at about
  1.3 tokens a second (normally about 24) with a system load average near 300 and the CPU mostly idle. So the prompt cache explains the
  memory use but is not the main cause of the slowdown, which looks like the state of the machine since it ran low on battery and slept.

#### L16 addition 2: cut-off check on CTI-MCQ (written 2026-12-03, before any answer was scored; Qwen had not run)
- Why: counting cut-off replies (not scoring them) showed that the registered 16-token limit on CTI-MCQ leaves very different numbers of
  replies without any letter: Cisco 25 of 2,500, Llama-3.1-8B 163 of 2,500. Unparsed replies count as wrong, so this gap (5.5 points)
  exceeds the +0.02 pass threshold. This addition is motivated by that count, which is a result of the run; it is disclosed as such.
- What: after the registered answers, each of the three models is asked again every CTI-MCQ item whose reply was cut off (`truncated`),
  whether or not a letter could be parsed, with the same prompt and settings and a limit of 512 new tokens. Same parser. A second reply
  that is still cut off is scored as it is. One pass.
- Rule: the registered MCQ comparison is reported unchanged. The same comparison is also computed with the second replies in place of the
  cut-off ones. MCQ counts as passed in V1 (and in V2) only if it passes BOTH ways. The check can only make passing harder.
- Not covered: held-out MMLU (reported only), the CWE sets (limit 512) and the severity sets (reported only).

#### L16 stage 1 RESULT (REAL data; run 2026-12-02 to 2026-12-04; scored once, 2026-12-04, `l16_analyse.py`; `results/block_l16_models.json`)
**V1 holds, V2 fails, C holds. By section 7 the verdict is therefore "not shown": V2 failed on CTI-MCQ, labelled "no edge of 3 points".**
Stage 2 cannot change this verdict.

| accuracy | Cisco | Llama-3.1-8B (parent) | Qwen2.5-7B |
|---|---|---|---|
| CTI-MCQ (2,500), as registered | 0.636 | 0.475 | 0.626 |
| CTI-MCQ, cut-off replies replaced (addition 2) | 0.637 | 0.492 | 0.626 |
| CTI-RCM (1,000) | 0.704 | 0.573 | 0.596 |
| CTI-RCM-2021 (1,000) | 0.656 | 0.518 | 0.573 |
| Fresh 2026 CVEs, RCM (500) | 0.506 | 0.358 | 0.392 |
| MMLU held out (500, non-security) | 0.524 | 0.396 | 0.650 |

| Cisco minus other, paired bootstrap | gain | 95% interval | label |
|---|---|---|---|
| Llama: MCQ | +0.161 | +0.140 to +0.182 | pass |
| Llama: MCQ, cut-off check | +0.146 | +0.124 to +0.167 | pass |
| Llama: pooled RCM | +0.135 | +0.116 to +0.153 | pass |
| Qwen: MCQ | +0.010 | -0.009 to +0.029 | no edge of 3 points |
| Qwen: MCQ, cut-off check | +0.011 | -0.008 to +0.030 | no edge of 3 points |
| Qwen: pooled RCM | +0.096 | +0.075 to +0.116 | pass |

- C: fresh-CVE gain over Llama +0.148 (interval +0.108 to +0.188) against +0.131 on CTI-RCM; met.
- CTI-VSP (reported, not judged), mean absolute score error, Cisco against Llama: CTIBench 1.88 against 1.86 (difference interval -0.14 to
  +0.18); fresh CVEs 2.49 against 1.78 (+0.45 to +0.97, Cisco worse). Cisco had no parsable vector on 6.0% and 11.4% of these (Llama 0.4% and
  0%); each counts as an error of 10, which could account for much of the fresh-set gap. Field match: 0.72 against 0.71; 0.66 against 0.70.
- Replies without a parsable answer, CTI-MCQ: Cisco 1.3%, Llama 6.5%, Qwen 0%. CWE sets: at most 1.1% for every model.
- MMLU held out: Cisco is also +0.128 above Llama on non-security questions, so not all of the gain over the parent is shown to be specific
  to security. Llama had no parsable letter on 29% of these (16-token limit; Cisco 11%), and addition 2 does not cover this set, so that gap
  is not interpretable. Against Qwen, Cisco is -0.126.
- Run notes: besides deviation 1, the Mac lost power during the Llama run (2026-12-03) and the Qwen run (2026-12-04, RCM-2021, followed by a
  slow period and a restart). Each run resumed from its answer cache; bitwise identity across restarts was not checked.
- Not run: stage 2 (R1, R2, E; permitted by section 5 because V1 holds) and the optional LoRA arm (section 6). Whether to run them is the
  author's decision, in view of section 10 (verdict "not shown": the Cisco line stops).

#### L16 stage 2: details fixed before running (written 2026-12-04, after the stage-1 result, before any stage-2 code ran)
- Run at the author's request ("Run routing test") after stage 1 gave "not shown". Section 5 permits it because V1 holds. **It cannot change
  the stage-1 verdict**: whatever R1, R2 and E show, "Cisco is a worthwhile specialist node" stays not shown (V2 failed).
- Section 5 leaves some points open; they are fixed here:
  - Answer modes are three adapters of the security node (`security_mcq`, `security_cwe`, `security_cvss`): the request text is the single
    user turn; token limits 16, 512, 640 set on the node. The 50 check items per task are drawn with seed 0 from CTI-MCQ, CTI-RCM and
    CTI-VSP. The check compares the raw reply text with the cached stage-1 reply and reports the number equal. A difference caused by a bug
    in the new code may be fixed and the check repeated, disclosed; any other difference is reported as it is.
  - Router training pool. Security: all LoRA training CVE descriptions as they are; all CyberMetric-2000 questions in the CTI-MCQ prompt
    layout (so both classes have multiple-choice text of the same format); the security half of the 400 synthetic messages. Other: the 1,000
    MMLU router-training questions; 1,500 Banking77 train messages, 1,500 Dolly instructions without a security word and 600 ham SMS (the
    sizes and filter of `scripts/train_topic_router.py`); the other half of the synthetic messages. Smishing SMS are not used (section 5
    does not list them). Any pool text equal to one of the 44 or 58 test messages, or any CyberMetric question or CVE description found in a
    CTIBench or fresh prompt, is removed and counted.
  - Split, as in the earlier router script: the pool without MMLU and synthetic is shuffled (seed 0), 80% trained on, 20% held out; the
    synthetic messages likewise (seed 1), training copies repeated 5 times. MMLU keeps its fixed 1,000 / 500 split. Trainer: `tfidf-lr`
    (seed 0). One run, threshold 0.5.
  - R1 is measured on the 5,500 CTIBench items (MCQ, both RCM files, VSP), as the topic planner would route their prompts; the fresh CVE
    prompts are reported beside it. R2 is measured on all held-out non-security items together (500 MMLU plus the held-out other pool and
    synthetic messages); shares by source and on the 44 and 58 messages are reported.
  - E: security items are the 5,000 with an accuracy and a Qwen answer (MCQ as registered, both RCM files, fresh RCM; not VSP). Non-security
    items with an answer from both models are only the 500 held-out MMLU questions, so "as many" is done by giving the two groups equal
    weight: E = (mean over security items + mean over the 500) / 2, each item answered by Cisco if routed there, else by Qwen2.5-7B.

#### L16 stage 2 RESULT (REAL data; run once, 2026-12-04; `results/block_l16_mesh_check.json`, `results/block_l16_mesh.json`)
**R1 holds, R2 fails. The stage-1 verdict, "not shown", is unchanged; V2 and R2 are the failed conditions.**
- Answer check: 150 of 150 replies through the mesh equal the cached stage-1 replies (50 each of CTI-MCQ, CTI-RCM, CTI-VSP). The node could
  not parse 1 MCQ and 3 CVSS replies (those steps fail).
- R1: 0.997 of the 5,500 CTIBench items routed to Cisco (needed 0.95): MCQ 0.994, the other files 1.000. Fresh CVE prompts: all.
- R2: 0.065 of 1,253 held-out non-security items routed to Cisco (allowed 0.02): MMLU 0.148 (74 of 500), ham SMS 0.027, synthetic 0.024,
  Dolly 0.014, Banking77 0.000.
- Test messages (reported): security 15 of 22 and 24 of 30 sent to Cisco; other 0 of 22 and 0 of 28.
- E (reported): equal-weight accuracy routed mesh 0.637, always Qwen2.5-7B 0.618, always Cisco 0.582. Security items: 0.641, 0.586, 0.641.
  MMLU held out: 0.634, 0.650, 0.524. No interval was computed.
- Router: trained on 9,479 entries (one CVE description or question removed as found in a held-out prompt); held-out security recall 0.976;
  kept in `~/slmesh-work/l16/router`, sha256 f1d7d4f8...1436.
- The check ran partly on battery power; its replies matched. The optional LoRA arm was not run. No threshold, pool or model was changed
  after seeing these results.

#### L16 correction to addition 2 (written 2026-12-04, found while checking the paper's numbers)
Addition 2 gives "replies without any letter: Cisco 25 of 2,500, Llama 163". The 25 are the Cisco replies that were cut off before a letter;
7 more Cisco replies were complete but had no letter, 32 in all (Llama: all 163 were cut off). The gap is 5.2 points counting all, 5.5 counting
the cut-off ones. The registered rule, the re-asked items and every score are unaffected.

---

## Added 2026-12-05: experiment log, blocks L17 and L18

### Block L17: PRE-REGISTRATION of Cisco for CVE-to-CWE mapping only (written and committed 2026-12-04, BEFORE any L17 data is built or run)
Approved by the author on 2026-12-04 ("Approve plan") from `PLAN_L17_DRAFT.md`, after being told that it reopens a line L16's rule had stopped.
Follow-up suggested by L16 results (†).

#### Why, and what must be disclosed
L16 gave "not shown": Cisco did not beat Qwen2.5-7B on CTI multiple choice (V2), and the topic router sent 6.5% of held-out
non-security items to Cisco (R2, cap 2%). L17 is a **follow-up suggested by those results**: Cisco led Qwen by about 0.10 on CVE-to-CWE
mapping, and an after-the-fact look showed 74 of 500 MMLU questions misrouted with the exam wording against 24 without it.
**L16 section 10 said that after "not shown" the Cisco line stops. L17 reopens it with a narrower claim.** Any report must say so.
L16's verdict stands.

#### Claim
Routing CVE-to-weakness (CWE) requests to Foundation-sec 1.1 8B, and everything else to Qwen2.5-7B, maps weaknesses more accurately
than Qwen alone without sending other requests to the specialist.

#### Data (all local; no download)
| set | items | note |
|---|---|---|
| New 2026 CVEs from the 5,418 NVD candidates not used in L16 (not in CTIBench or LoRA training), weekly draw, seed 1 | 2,000 test + 500 router dev | same publication window as L16's fresh set |
| MMLU test questions not among L16's 1,500, computer_security excluded (12,442 left) | 2,000 training, 500 dev, 1,000 test | |
| CTI-MCQ | 2,500 | now a negative: it should go to Qwen; already seen in L16 |
| Dolly, Banking77, ham SMS rows not used in L16's router pool | counted when built | |

#### Models and prompts
As in L16 (same quantised files, runtimes, temperature 0, 512 tokens). CWE test items are asked two ways, fixed in advance: half in the
CTI-RCM prompt, half as a plain question with the description ("Which CWE does this vulnerability belong to? ..."), so the router
cannot pass on the benchmark's wording alone.

#### Router
Positive class: CWE-mapping requests (L16's 3,000 training CVE descriptions, in the same two forms in equal numbers). Negative class:
everything else, with the exam layout used only on negatives and CVE layouts balanced against non-CWE CVE questions if such rows are
written before registration. TF-IDF + logistic regression. The threshold is the lowest value with at most 1% false routing on the **dev**
set; then frozen. The L16 held-out items are not used to tune anything.

#### Criteria (all required)
- A: on the 2,000 new CVEs, Cisco minus Qwen CWE accuracy: paired bootstrap 95% interval above 0 and gain at least 0.02.
  (Power: about 1.0 for a true gain of 0.06; 0.6 to 0.8 for 0.03.)
- R1: at least 0.95 of the CWE test requests routed to Cisco, in each of the two prompt forms.
- R2: at most 0.02 of the non-CWE test items (MMLU, CTI-MCQ, Dolly, Banking77, ham) routed to Cisco, and at most 0.05 in each source.
One run. If any fails: not shown, and the Cisco line stops for good.

#### Cost
Local only. Cisco 2,000 items about 4 to 5 hours, Qwen about 2 to 3 hours at normal speed; **on the charger throughout**.

#### Details fixed at registration
- Open points of the draft: the stop rule is reopened and the claim is weakness mapping only; no extra non-mapping CVE-text rows are written,
  so the negatives hold none (a limit: the router is not shown to separate mapping from other questions about a CVE).
- New CVEs: NVD candidates of L16's fresh window, minus L16's fresh and LoRA CVEs, CTIBench ids and repeated or already used descriptions;
  `sample_weekly(2800, seed 1)`, first 2,500; first 2,000 test, last 500 dev. In each, first half in the CTI-RCM prompt, second half as
  the plain question in `research/l17.py`.
- Router training: L16's 3,000 LoRA CVE descriptions (any found in a CTIBench prompt removed), half in each form; negatives: 2,000 MMLU,
  1,500 Banking77, 1,500 Dolly, 600 ham (none used by L16's router), and CyberMetric questions in the exam layout (any found in CTI-MCQ
  removed). Dev negatives: 500 MMLU, 200 each of Banking77, Dolly, ham. Test negatives: 1,000 MMLU, 500 each of Banking77, Dolly, ham, and
  all 2,500 CTI-MCQ. Seed 1; the trainer's seed 0. Synthetic messages are not used.
- Threshold: lowest of 0.01, 0.02, ... 0.99 with at most 1% of dev negatives routed.
- **Order and gate:** routing (R1, R2) runs first; no model is needed. If either fails, the verdict is already "not shown" and **the model runs
  are not started**. This gate uses routing only, never accuracy.
- A: all 2,000 new CVEs, both forms pooled; by form reported. Unparsed answers count as wrong. Reported: accuracy of the routed mesh on those
  items, truncated share, share of bare descriptions (no question around them) and of the 44 and 58 test messages routed.
- Verdict: shown only if A, R1 and R2 hold; one run; a crash resumes from its cache. Otherwise the Cisco line stops for good.

#### Limits that will remain
NVD labels are noisy; negatives and positives still come from different sources; no real user traffic; knowledge of vulnerabilities, not
finding bugs in code.

#### L17 routing result (REAL data; run once, 2026-12-04, before any L17 model answer; `results/block_l17_routing.json`)
**R1 and R2 hold, so the model runs go ahead.** R1: 1.000 (CTI-RCM form) and 1.000 (plain form) of the 2,000 new CVE
requests routed. R2: 0.0036 of 5,000 test negatives (banking77 0.008, cti_mcq 0.000, dolly 0.016, ham 0.012, mmlu 0.000). Threshold 0.02 (from dev: recall 1.000, false
0.0073). Reported: bare descriptions routed 0.995; the 44 and 58 test messages 0.069.
Reading: the very low threshold and near-perfect recall say that CVE descriptions are easy to tell from these negatives; the negatives hold
no other request about a CVE, so this is not evidence that the router tells weakness mapping apart from other CVE questions.

#### L17 result (REAL data; model runs once, 2026-12-04 23:40 to 12-05 05:34; `results/block_l17_models.json`)
**Verdict: shown. Route CVE-to-CWE mapping to the specialist.** A, R1 and R2 all hold.
| accuracy on 2,000 new 2026 CVEs | Foundation-sec 1.1 8B | Qwen2.5-7B |
|---|---|---|
| both forms | 0.5175 | 0.3900 |
A: Cisco minus Qwen +0.1275, 95% interval [+0.1045, +0.1515] (needed: above 0 and at least 0.02). By form (reported): CTI-RCM +0.117
[+0.084, +0.150]; plain question +0.138 [+0.105, +0.171]. The two models disagreed on 0.299 of items. Routed mesh on these items:
0.5175 (every one went to Cisco). Cut-off replies: Cisco 0.000, Qwen 0.0005. R1 and R2: see the routing result above.
Read with care: L17 is a follow-up suggested by L16's results and it reopened a line L16's rule had stopped; L16's "not shown" stands.
The claim is CVE-to-CWE mapping only. Absolute accuracy is low (about half the answers are wrong). The negatives hold no other
question about a CVE. Nothing here is about finding bugs in code.

## Block L18: `slmesh auto` end to end, trained router against baselines (REGISTERED 2026-12-05, before any L18 data or number)
Asked for by the user as "L17"; that number is taken by the Cisco CWE block (running), so this is L18. Script `research/l18.py`.

**Question.** Run once on fresh items, does the router that `slmesh auto` trains (Qwen3-0.6B, mlx-lora) send security requests to the
specialist, keep other requests away from it, and earn more reward than the baselines?

**Mesh.** small = qwen3:0.6b, sec = Foundation-sec 1.1 8B Instruct Q4_K_M (llama-server), big = qwen2.5:7b-instruct; all asked the
request as it is, at most 512 tokens, temperature 0. Specialist: sec, domain `security`. No scam/benign data, so the tfidf-lr node is
expected to be skipped; the TF-IDF topic model (fallback router) is trained.

**Data (REAL, local, no download).** Seed 2.
- CVE-to-CWE: 1,400 new 2026 NVD CVEs unused in L16, CTIBench and L17; weekly draw; 800 examples, 600 test; half CTI-RCM prompt, half plain.
- MMLU: 700 questions in neither L16 nor L17, computer security excluded; 400 examples, 300 test; "answer with only the letter" prompt.
- Banking77 test split: 700 messages; 400 examples, 300 test; the 77 labels listed after the message; right = exact label.
- Test only, no right answer (misrouting only): 300 Dolly instructions and 300 ham SMS unused in L16 and L17.
`slmesh auto` gets the 1,600 examples and splits them itself (train / dev / guard / test, seed 0). The 1,800 L18 test items are never
given to it.

**Routing labels and reward.** Best route = cheapest node whose answer was right, the strongest node among equally cheap ones; if none was
right, the strongest node of the request's domain (highest accuracy on that domain in the training rows). Reward = right - 0.3 x cost/40;
costs from the model cards (small 1, sec 8, big 8). "Right" for CWE = last CWE id in the reply; NVD labels are noisy.

**Compared on the L18 test items.** The trained router (judged whether or not the guard deploys it); the TF-IDF topic router (fallback);
the skill-table bandit; the best single node chosen on train + dev; the oracle (best node per item, upper bound, not a baseline). All use
the node versions `slmesh auto` ends with.

**Criteria (all required, trained router).**
1. At least 95% of the 600 security test items go to sec.
2. At most 2% of the 1,200 non-security test items go to sec.
3. Mean reward on the 1,200 graded items beats the best of the three baselines by at least 0.02, paired bootstrap 95% interval above 0
   (10,000 resamples, seed 0).
Otherwise: not shown. If the router cannot be trained or served: not shown.

**Rules.** One run; no change of data, prompts, settings or criteria after a number exists. A crash from infrastructure (server, power,
disk) resumes from the cached answers and is disclosed. A code fix needed after this commit but before the first L18 number is allowed
and listed here. Before the run, the real-model code path is smoke-tested on separate hand-made SYNTHETIC items that are not reported as
results. Starts after L17 has finished.

**Expected risk, stated in advance.** Criterion 1 can fail by construction: a security item that only another node answers right is
labelled with that node. Qwen3-0.6B may also not learn the split between the two 8B models, which cost the same.

Fix before any L18 data or number (2026-12-05): the first `data` call stopped without writing anything, because a weekly draw sized for
1,600 yields only 1,029 CVEs (many weeks of the window are sparse; 2,780 unused CVEs exist). The draw now uses the smallest per-week quota
that yields 1,400, seed unchanged; weeks with more records therefore give more than weeks with few.

Code fix before any L18 number (2026-12-05, after L17 and a first smoke test): `slmesh auto` dropped from train and dev every row whose
whole prompt was near-duplicate (Jaccard >= 0.8) to a guard or test row, so requests sharing a long template counted as copies: of 400
Banking77 examples 8 would have reached train and 1 dev. A row is now dropped only if the text without widely shared lines and sentences
is also near-duplicate (`autorun/data.HeldOut`). On the L18 examples the split went from 708 train / 113 dev to 955 / 159; the Banking77
and CVE rows still dropped were read and are near-copies. Found by splitting the L18 examples; no model had answered any L18 item. The
smoke test (made-up items; its trained router sent everything to the node in the specialist slot and the guard rejected it, as labels
built from mostly unanswerable items would predict) was run again after the fix.

Crash and second code fix (2026-12-05, run started about 05:55): the run stopped at 06:00 in the first bake-off, after 752 cached answers
of the small node and before any router, score or L18 number existed. On one CVE example qwen3:0.6b looped and Ollama returned HTTP 500
"prediction aborted, token repeat limit reached", the same on each of three replays of that request; the code treated it as a dead
server. It is now an empty reply from the model, which scores as wrong like any unparsed answer (`backends/http.py`). The run is resumed
from its cache with no change of data, prompts, settings or criteria.

Second crash and scoring fix (2026-12-05, about 14:15): the resumed run collected every node answer, including all 1,200 graded test
items, then stopped with a KeyError in `research/l18.py` before any test score was computed or shown. 300 graded test rows (one CVE prompt
form) differ from their cached form only by surrounding whitespace, and the two lookups used the id of the untrimmed text. Both now use the
id of the normalised row. This is a script bug, not an infrastructure failure, so the rule above did not cover it; it is a departure and is
disclosed as one. The disk had also filled to 212 MB and iCloud had offloaded the repository, so the fixed script was run from an export of
commit 9df660b under ~/slmesh-work/l18-code. No node was asked anything again (answer cache 9,016 lines before and after).

### L18 result (REAL data, REAL models, run once): NOT SHOWN

| router (1,800 test items) | reward (1,200 graded) | security to sec (600) | non-security to sec (1,200) |
|---|---|---|---|
| trained Qwen3-0.6B | 0.502 | 1.7% | 0.2% |
| TF-IDF topic router (fallback) | 0.539 | 100% | 44.7% (SMS ham 96%, Dolly 81%, MMLU 1.3%, Banking77 0%) |
| skill-table bandit | 0.533 | 0% | 0% |
| best single node (small) | 0.453 | 0% | 0% |
| oracle (upper bound) | 0.740 | | |

Criterion 1 (>= 95% of security to sec): FAILED (1.7%). Criterion 2 (<= 2% of non-security to sec): met (0.2%). Criterion 3 (reward beats the
best baseline, here the TF-IDF router, by >= 0.02): FAILED, -0.037 [-0.068, -0.007], so the trained router was worse. No unparsed router
replies. The guard had already rejected the trained router during the run; the version `slmesh auto` left live was the bandit.

Test accuracy by source (small after its LoRA / sec / big): CVE with the CTI-RCM prompt .500 / .577 / .440; CVE plain .413 / .467 / .373;
MMLU .367 / .610 / .687; Banking77 .563 / .607 / .673.

Limitations. The router's training labels and the skill table come from the bake-off of the tuned small node on the rows it was tuned on
(security accuracy .624 on train, .443 on dev), so they overstate that node and send security to it. The TF-IDF router's threshold was 0.02,
the lowest value that kept off-domain dev requests out; dev held no casual text (Dolly and SMS ham are test only), so the dev check missed
the misrouting. Reward counts graded items only and does not charge that misrouting.

After the fact, exploratory, not a verdict (~/slmesh-work/l18_threshold.py, the saved TF-IDF model on the same test items): at threshold 0.5
it takes 600/600 security, 5/300 ham, 0/300 Dolly, 0/300 MMLU, 0/300 Banking77 (0.4% of non-security). Any claim for that setting needs a
new registered test on unused items.
