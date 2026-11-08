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
   - *SMS Phishing Dataset for ML and Pattern Recognition* (Mishra and Soni, Mendeley Data,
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
