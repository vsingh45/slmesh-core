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
| RQ5 | Does an RL-trained LLM router (Agent Lightning) beat the bandit and the cascade? | E5 (planned) |

## Arms

- **B-small / B-sec / B-big**: one fixed judge (classifier, security model, big model).
- **Rules cascade**: classifier → security if unsure → big if still unsure. Thresholds swept in E2.
- **Learned (LinUCB)**: contextual bandit choosing among routes from cheap text features, updated online from one reward per request.
- **Learned (frozen)**: same, but learning stops at a cut-over point (E4) — the "shipped router" case.
- **RL router (planned)**: a small LLM router trained with Agent Lightning on real harness rollouts.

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

## Pilot results (simulated, `results/sim-v0` in this folder)

**Caveat:** these come from the simulated backend with *assumed* model skills
and a 91-item synthetic dataset. They validate the pipeline and suggest
hypotheses; they are not evidence about real models. Std across seeds is
large relative to some gaps.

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

1. **Real backends, E1 only:** run `python research/run.py --exp E1 --mesh examples/link-checker/mesh.yaml` on a laptop
   with Qwen3-0.6B and Gemma 3 1B (Ollama), Foundation-sec-8B-Instruct and
   FunctionGemma (llama.cpp). Replace the assumed skills with measured ones.
2. **Real data:** add a licensed SMS/email phishing corpus (check each dataset's
   license before use) alongside the synthetic seed set.
3. **Post-classification learned router** that sees classifier label + confidence.
4. **Calibration:** small-model confidences are often miscalibrated; measure
   and correct (temperature scaling) before trusting cascade thresholds.
5. **E5 — RL router via Agent Lightning:** route a small LLM router's calls
   through the AGL proxy, train on real-harness rollouts with this reward.
6. **Drift + versioning:** test whether `slmesh.lock` mismatches predict router
   staleness (links to the Stale Facts work).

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
