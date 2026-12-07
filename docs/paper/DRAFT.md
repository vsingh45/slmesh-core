# When Does Routing Help? Cheap Baselines, Confidence Thresholds and Guarded Self-Training in a Small-Model Mesh

**[AUTHORS, AFFILIATIONS — to be supplied]** · **[VENUE — to be chosen; written in IEEE style]**

*Draft, 2026-12-05. Bracketed notes marked WRITER or CITATION NEEDED must be resolved or removed before submission.*

## Abstract

Systems that serve several small language models behind one endpoint need rules for choosing which model answers each
request, and for learning from new labels without getting worse. We report an empirical study of these choices on two real
text-classification datasets (SMS phishing and Banking77 intents, the latter regrouped by us into a security-versus-other
task) using a 0.6B-parameter model, stronger local models and TF-IDF logistic regression, all run on one laptop. Later
experiments were registered in the project log before they were run; earlier ones are reported as exploratory. We find
that (i) confidence verbalised by the untrained small model was near or below chance as a signal of correctness, whereas
probabilities from TF-IDF or from the label logits of a fine-tuned model were usable; (ii) a TF-IDF-first cascade matched a
fine-tuned small model on in-distribution Banking77 data while sending it 2.6% of messages; (iii) under intent shift an
oracle router had clear headroom, but neither of two cheap learned routers beat a confidence threshold tuned on a held-out
fold (best learned router: −0.006 reward, 95% interval −0.029 to +0.011); (iv) with simulated 20% label noise, no
tested acceptance rule for scheduled retraining both avoided every harmful model update and kept learning; and (v) letting
a security-specialised 8B model veto training labels raised macro-F1 under that noise by 0.073 over the guard alone, in all
20 stream orders, but it failed our registered safety criterion (one harmful update) and learned new intents less well than
retraining without the check; a second attempt with a fuller checker prompt did not pass its pre-registered gate; and (vi) on a
public cyber-threat-intelligence benchmark that security model was more accurate than the general model it was built from, but
not than a general 7B model on multiple-choice questions, and the topic router that sent it work exceeded our limit on wrongly
routed requests, so it was not shown to be a worthwhile specialist node. A registered follow-up, which reopened a line that test's
stop rule had closed, showed a narrower claim: on 2,000 new vulnerability descriptions the specialist mapped weaknesses more
accurately than the general model (0.518 against 0.390) while a topic router kept other requests away from it. In a further
registered end-to-end run, a 0.6B language-model router trained automatically by our tool sent only 1.7% of security requests
to the specialist and earned less than a TF-IDF topic router, which in turn sent 44.7% of other requests to the specialist. A planned
comparison of reinforcement-learned and supervised language-model routers was not run. The contribution is a set of
bounded, mostly negative results with their protocols, not a new routing method.

**Index terms:** small language models, model routing, model cascades, confidence calibration, self-training, label noise.

## I. Introduction

Small language models are argued to be sufficient and economical for many invocations in agentic systems [1]. Using them
well raises an allocation question: which model should answer a given request? Cascades that try an inexpensive model first
[2] and learned routers that predict which model to call [3], [4], including routers trained with reinforcement learning
[5], are established answers, usually evaluated between large hosted models on question-answering workloads. We ask how
these choices behave at the small end of the scale, where the cheap option can be a bag-of-words classifier, the expensive
option is a local model of a few billion parameters, and labels for retraining arrive over time and may be wrong.

We study this in SLMesh, a system that places several small models and classifiers behind one endpoint. The research
questions below were organised for this paper after the experiments were run; the original project plan was broader and
included learning from implicit user feedback, which this paper does not study (no real feedback was collected).

- **RQ1.** Which confidence signals can gate a cascade?
- **RQ2.** Does a cheap-first cascade match a stronger model at a lower escalation rate?
- **RQ3.** Under distribution shift, does a learned router beat a tuned confidence threshold?
- **RQ4.** Can an acceptance test keep scheduled retraining from making a model worse when some labels are wrong?
- **RQ5.** Does letting a second model veto training labels make that retraining better and safer? (Posed after the RQ4
  experiments.)
- **RQ6.** Is a security-specialised model a worthwhile node of such a mesh on the tasks it is built for? (Posed after the
  RQ5 experiments.)
- **RQ7.** Is the specialist worth routing to for weakness mapping alone? (A follow-up to RQ6.)
- **RQ8.** Does a small language-model router, trained automatically from a bake-off of the nodes, beat simpler routers on
  fresh items?

Our contributions are:

1. Measurements of several confidence signals on small models, showing that gating quality depends on where the confidence
   comes from (Section V-A).
2. A registered replication, on a second dataset, of a TF-IDF-first cascade, together with a five-seed comparison of the
   fine-tuned small model against TF-IDF that separates what is robust from what depends on the baseline (V-B, V-C).
3. A cross-fitted routing-under-shift protocol in which every message has an outcome from a small model that never trained
   on its intent, and a negative result for two cheap learned routers (V-D).
4. A negative result on guarded self-training: three acceptance rules, none of which was both safe and productive under
   simulated label noise (V-E).
5. A registered test of label checking by a second model: a gain under label noise that nevertheless failed its safety
   criterion, with a measured cost on new intents (V-F).
6. A registered test of a security-specialised model as a mesh node, against both its parent model and a strong general
   model, with a topic router in front of it (V-G).
7. A registered follow-up showing that routing only weakness mapping to the specialist raises accuracy on new
   vulnerabilities (V-H), with the limits of that claim.
8. A registered negative result for an automatically trained language-model router, and the failure of the TF-IDF router
   beside it on kinds of text its examples did not contain (V-I, V-J).

We do not claim that cascades, threshold routing or guard sets are new.

## II. Related Work

**Cascades and routers.** FrugalGPT studies strategies for lowering inference cost and learns cascades over hosted models
[2]. Hybrid LLM routes a query to a small or large model according to predicted difficulty and a desired quality level [3].
RouteLLM trains routers between a stronger and a weaker model from human preference data [4]. Router-R1 trains a language
model with reinforcement learning to route and aggregate over several models across multiple rounds [5]. For deferral in
cascades, Gupta *et al.* report that learned rules over token-level uncertainty can beat simple aggregates of it [20];
AutoMix escalates according to a small model's self-verification, using a router that allows for the noise in it [21];
others add early abstention [22], conformal prediction for a distribution-free accuracy guarantee [23], reuse of the
large model's strategies as context for the small one [24], or reinforcement learning to calibrate the small model's
stated confidence [25]. We propose no new deferral rule and give no guarantee. We ask, on small classification tasks and
very small models, whether a learned router improves on a threshold on a confidence or topic score.

**How much routers gain.** Benchmarks such as RouterBench [26] and LLMRouterBench [27] compare routing methods under one
protocol, and [27] reports that many perform similarly and that several recent ones do not reliably beat a simple
baseline. A well-tuned nearest-neighbour router can match or beat learned ones [28], and many methods have been reported
to level off far below an oracle [29]. A study of six commercial routers found none better than random choice between two
well-chosen models at matched cost [30], and another found that a deployable prompt router recovered only a small share of
the oracle's gain over the best single model [31]. Our two negative router results (Sections V-D and V-I) point the same
way, at a much smaller scale and with few models; they are not a general test of learned routing.

**Confidence and selective prediction.** Neural network confidence can be poorly calibrated [7]. Selective classification
lets a model reject inputs to reach a chosen risk level [32]. Language models' verbalised confidence tends to be
overconfident [33], and for small open models a recent study separates calibration from certified deferral and finds that
few model-task pairs earn a certificate [34]. Our measurements concern a narrower question: whether the probability a small
model gives its label separates its correct from its wrong answers well enough to gate escalation.

**Bandits.** LinUCB [6] is a standard linear contextual bandit. We use it as one cheap online router; as discussed in
Section VII, the text features we gave it were designed for SMS scams and transfer poorly.

**Security-specialised models.** CTIBench [16] evaluates language models on cyber-threat-intelligence tasks, among them
multiple-choice knowledge questions, mapping vulnerability descriptions to weakness classes and predicting severity vectors,
and CyberMetric [35] is a set of multiple-choice security questions. Foundation-sec is a security-specialised model family
derived from Llama 3.1 [17]; its report describes the first instruct release [15], and we ran the later version 1.1 [36].
We ask a narrower, system-level question: given a strong general model of similar size, does adding the specialist as a
routed node pay off?

**Noisy labels.** Removing suspected mislabelled examples before training is long established: Brodley and Friedl filter
them with consensus or majority votes of classifiers [13], and confident learning estimates the joint distribution of given
and true labels from predicted probabilities to prune examples [14]. Recent work brings language models in, to relabel
samples that small models flag as noisy [37], or studies how to learn from labels that a language model produced, by
calibrating the classifier [38], weighting samples through co-training [39] or iteratively refining the labels [40]. Our
check is a much simpler filter, one pretrained model that must agree with each label, placed inside a guarded retraining
loop. We did not compare it with any of these methods.

**Model updates that do not regress.** A new model version can get wrong what the old one got right. Positive-congruent
training penalises such negative flips during training [41], a compatibility adapter has been proposed for the same
problem when language models are updated [42], and item-level churn has been recommended as a measure to report beside
accuracy [43]. We leave training unchanged and instead gate deployment on a held-out guard set. We found no rule among those
we registered that met all of its criteria under noisy labels (Section V-E).

**Agent training frameworks.** Agent Lightning [12] decouples agent execution from reinforcement-learning training. We
integrated it for router training but report no results from it.

[WRITER: sources [20]-[43] were checked against their arXiv or publisher records and abstracts only (2026-12-05); read
each paper before submission. Several are recent preprints.]

## III. System

SLMesh exposes one OpenAI-compatible endpoint. A planner chooses a route for each message: a small judge, a security judge,
a larger judge, or a cascade or gated combination. A judge returns a verdict and a confidence. The *rules cascade* asks the
next judge when confidence falls below a threshold. Feedback returns as labels and rewards. Retraining is gated by a guard
set that is never trained on; accepted models are numbered, can be rolled back, and are recorded with file hashes.

For V-G we added two parts. A *topic planner* chooses the security judge from a TF-IDF logistic-regression model over the request
text, before any language model is called. The security judge also gained *answer modes*, in which the request is passed on
unchanged and the reply is read as a multiple-choice letter, a weakness (CWE) identifier or a CVSS severity vector.

For V-I the tool gained a one-command *automatic mode*: it splits labelled examples into training, development, guard and test
parts, asks every node each training item once (the *bake-off*), fine-tunes the small node, builds a skill-table bandit and a
language-model router from the bake-off, and deploys only what the guard accepts. After that run a *simple mode* was added in
which the examples carry only a domain label and one TF-IDF model per specialist routes (V-J).

Unless stated otherwise, the reward for one message is +1 for a correct verdict, −1 for a missed scam and 0 for a false
alarm, minus 0.3 × c / 40, where c is a relative cost in "cost units". Cost units are fixed per model (small model 1,
security and 7B models 8, TF-IDF 0.05, large model 40 in simulation). They are not measurements of money, energy or time.

## IV. Experimental Setup

### A. Data

| Dataset | Type | Use in this paper |
|---|---|---|
| SMS phishing [11]: 5,971 messages (4,844 ham, 489 spam, 638 smishing) | Real | Binary smishing vs ham; spam dropped. Train 180, test 120, guard 100, dev 200 (59 scam), eval2 600 (200 scam) |
| Banking77 [10]: 13,083 queries, 77 intents | Real | 77-way (train 8,501, validation 1,498, test 3,079) and our binary security view |
| Security view of Banking77 | Real text, **our grouping** | Train 8,400 (465 security), guard 100 (40), test 2,799 (160), unseen-intent 1,236 (361; seven intents absent from training) |
| Router folds from Banking77 | Real text, our grouping | 13,078 messages in six intent-disjoint folds, one security intent per fold (1,039 security messages) |
| CTIBench [16] | Real benchmark | Multiple choice (2,500), CVE-to-CWE (two files of 1,000), CVSS vector (1,000) |
| Fresh CVEs from the National Vulnerability Database [46] | Real; labels as published | 500, published 2026-01-01 to 2026-11-30, drawn over weeks from 5,918 candidates |
| For V-H: new 2026 CVEs not used in V-G, MMLU questions not used there, CTIBench multiple choice, Dolly, Banking77, SMS ham | Real | 2,000 CVEs for accuracy, 500 for router development; 5,000 non-CWE test items |
| For V-I: further 2026 CVEs, MMLU, Banking77 test, Dolly, SMS ham | Real | 1,600 labelled examples given to the tool; 1,800 test items (600 CVE, 300 MMLU, 300 Banking77 graded; 300 Dolly, 300 ham without a right answer) |
| MMLU [19], all subjects but computer security | Real | 1,000 router training, 500 held out as non-security questions |
| Router training for V-G: CVE descriptions (2022–2024), CyberMetric questions [35], Dolly instructions [45], Banking77, SMS ham, AI-written messages | Real and **synthetic** | 9,479 entries after an 80/20 split (synthetic training copies repeated five times) |
| SAM and finance rule sets | **Synthetic** | Facts invented, labels from rules, text written by llama3.1:8b; **labels not hand-checked** |

The security/other grouping is our judgement and is not part of Banking77. In Banking77 experiments "scam" denotes the
security class; these messages are account-security requests, not scams. The SMS corpus is easy: smishing and ham differ in
style, some labels are noisy, and its dataset page thanks the authors of an earlier SMS spam study [47] for making messages
available and links to their collection; we did not measure the overlap.

### B. Models

- **Small model:** Qwen3-0.6B [9] (MLX [44] bf16 weights), untrained or fine-tuned with LoRA [8].
- **TF-IDF:** word 1–2-gram TF-IDF with logistic regression. Two configurations appear on Banking77 and are not
  interchangeable: the *registered baseline* (sublinear term frequency, minimum document frequency 2, C = 10) and the
  *tool baseline* (sublinear term frequency, C chosen by five-fold cross-validation on the training data).
- **Larger local models:** Cisco's Foundation-sec 1.1 8B Instruct, 4-bit [36], used for smishing and as the label checker in V-F; Qwen2.5-7B-instruct [18] as the escalation or "big"
  model. Their prompts were not tuned for these tasks.
- **For V-G:** Foundation-sec 1.1 8B Instruct, Llama-3.1-8B-Instruct [17] and Qwen2.5-7B-instruct, all 4-bit (Q4_K_M), the
  first served by llama.cpp with the chat template stored in its model file, the other two by Ollama.

LoRA settings on Banking77: 2 epochs, batch 8, 8 layers, learning rate 1e-4, maximum length 256, 5% internal validation,
bare-label completion. On SMS: 3 epochs, batch 4, 8 layers, learning rate 1e-4, 15% validation, 165 training messages after
removing near-duplicates of the test and guard sets. All runs used one Apple-silicon Mac with 32 GB of memory.

### C. Protocol

For blocks L2–L18, M1 and M2 (project identifiers), the setup, criteria and rule of one run were written into the project
log and committed to version control before the run. These registrations were **not** deposited in an external registry.
Follow-ups motivated by earlier results are L2, L4, L8, L9, L11, L13, L14, L15, L16 and L17, and are marked †. Crashed runs were resumed from
caches; the log records each such event. The cascade study on SMS (block K) fixed its protocol in advance; the remaining SMS
and simulation blocks are **exploratory**. Router comparisons use a paired cluster bootstrap over the 77 intents (10,000
resamples) with 95% intervals. Intervals over seeds are t-intervals.

## V. Results

### A. RQ1: Which confidence signals can gate a cascade? (exploratory, real data)

Table I reports the area under the ROC curve (AUROC) of confidence as a predictor of correctness; 0.5 is chance.

**Table I. Confidence as a signal of correctness**

| Data (n) | Model and confidence source | AUROC |
|---|---|---|
| Synthetic set* (91) | Qwen3-0.6B, verbalised | 0.54 |
| Synthetic set* (91) | Qwen3-0.6B, agreement of 5 samples | 0.58 |
| Synthetic set* (91) | Foundation-sec 8B, verbalised | 0.68 |
| Synthetic set* (91) | Foundation-sec 8B, agreement of 5 samples | 0.56 |
| SMS sample (300) | Qwen3-0.6B, verbalised | 0.42 |
| SMS sample (300) | Foundation-sec 8B, verbalised | 0.77 |
| SMS test (120) | Qwen3-0.6B, verbalised | 0.36 |
| SMS test (120) | Qwen3-0.6B untrained, label-token probability | 0.74 |
| SMS test (120) | TF-IDF probability | 0.98 |
| SMS guard (100) | LoRA Qwen3-0.6B, label-token probability | 0.94 |

\*Synthetic data; included to show that sampling agreement did not help.

The small model's verbalised confidence was never useful, and on real SMS it was higher when wrong than when right. Agreement
across samples did not repair it: the models were consistently wrong on the same items. On the same 120 test messages, the
untrained model's label-token probability (0.74) ranked errors better than its verbalised confidence (0.36). TF-IDF
probabilities and the fine-tuned model's label-token probability (measured on the guard set) ranked errors well (0.98 and
0.94), with expected calibration errors of 0.063 and 0.029. The other rows differ in data and sample size, so they should not be compared as a controlled ablation. With verbalised confidence,
threshold sweeps from 0.6 to 0.95 gave identical or nearly identical outcomes, because stated values clustered at a few
levels.

An early simulator, even when given measured per-model skills, predicted a cascade miss rate near 0.3 and no gain from
escalation, whereas the real cascade on the same synthetic items reached 0.059. We therefore draw no conclusions from
simulation.

### B. RQ2: Cheap-first cascades

**SMS, held-out test (exploratory, n = 120).** A cascade that asked TF-IDF first and the 8B security model when TF-IDF's
confidence was below the default threshold of 0.85 reached accuracy 0.975 at 1.7 cost units, against 0.942 at 8.0 for the security model alone. The
gap is four messages.

**SMS, fine-tuned small model (protocol fixed in advance, n = 600).** Table II shows that no cascade built around the LoRA
model beat the model alone.

**Table II. SMS eval2 (200 scam, 400 benign)**

| Arm | Accuracy | Miss rate | False-alarm rate | Cost |
|---|---|---|---|---|
| LoRA Qwen3-0.6B | **0.983** | 0.005 | 0.022 | 1.00 |
| TF-IDF | 0.950 | 0.090 | 0.030 | 0.05 |
| Foundation-sec 8B | 0.882 | 0.015 | 0.170 | 8.00 |
| TF-IDF-first cascade (0.85) | 0.957 | 0.035 | 0.048 | 1.36 |
| LoRA-first cascade (0.6) | 0.982 | 0.005 | 0.025 | 1.04 |
| LoRA-first gated (0.6) | 0.967 | 0.000 | 0.050 | 9.01 |

The LoRA threshold was chosen on a development set on which the model made no errors, so the rule selected the cheapest
setting; 0.6 should not be read as a good threshold. The second stage was weaker than the first on this corpus, flagging 17%
of benign messages.

**Banking77 security view (registered, L6).** The threshold, 0.81, was the smallest value whose out-of-fold TF-IDF accuracy
on the training data was at least 0.995. The second stage was the LoRA model.

**Table III. TF-IDF-first cascade on the security view (accuracy / macro-F1)**

| Test set | TF-IDF | LoRA | Cascade | Sent to LoRA |
|---|---|---|---|---|
| Test (n = 2,799) | 0.986 / 0.931 | 0.993 / 0.969 | 0.994 / 0.971 | 2.6% |
| Unseen intents (n = 1,236) | 0.803 / 0.685 | 0.807 / 0.741 | 0.826 / 0.733 | 12.9% |

Both criteria were met: test accuracy within 0.002 of the LoRA model with at most half the messages escalated, and
unseen-intent macro-F1 within 0.02 of it. The cascade was 0.008 below the LoRA model in unseen-intent macro-F1. On unseen
intents, TF-IDF was only 84.6% accurate on the messages it kept: its confidence degrades under shift. This result uses one
LoRA seed.

### C. Is the fine-tuned small model better than TF-IDF? (registered, L5, L10, L11†)

**Table IV. Five training seeds, registered baseline as comparator**

| Metric | LoRA mean (SD) | 95% interval | TF-IDF |
|---|---|---|---|
| Security test accuracy | 0.9925 (0.0013) | 0.9909–0.9940 | 0.986 |
| Security unseen-intent macro-F1 | 0.745 (0.030) | 0.708–0.782 | 0.685 |
| 77-way test accuracy | 0.888 (0.013) | 0.872–0.904 | 0.888 |

On the security view the model exceeded the registered baseline in all five seeds (unseen-intent macro-F1 0.718–0.787). On
the 77-way task it was tied. The result depends on the baseline: the tool's TF-IDF configuration scored 0.737 on the same
unseen-intent set, inside the model's interval, so an advantage over *that* baseline is not established. This second
comparison was not registered. The first single-seed run (L5) failed its 77-way criterion (0.884 against a bar of 0.888). L11
added seeds 3 and 4 after the spread of three security results had been seen.

### D. RQ3: Does a learned router beat a threshold under shift?

**No headroom on the easy task (descriptive).** On recorded SMS outcomes (600 messages), the small model's mean reward was
0.9742 and an oracle's 0.9790; another route was better for two messages.

**Headroom under shift (registered, M1).** On the 1,236 unseen-intent messages, the oracle choosing between the LoRA model
(cost 1) and Qwen2.5-7B (cost 8) exceeded the better fixed route by 0.092–0.110 across five LoRA seeds (gate: 0.05). The 7B
model was the best fixed route (reward 0.816).

**Cross-fitted routing (registered, M2).** Seven unseen intents are too few to split, so we assigned the 77 intents to six
folds, each containing one security intent, and trained six small models, each excluding one fold. Every message thus has an
outcome from a small model that never saw its intent. Pooled over 13,078 messages, the oracle exceeded the best fixed route
by 0.062, with at least 0.03 in five of six folds. The headroom was concentrated in two folds (0.110 and 0.096), in which
the small model recalled only 0.22 and 0.37 of the held-out security intent.

For each test fold, thresholds were tuned on a development fold and routers trained on the other four. The learned routers
were a TF-IDF logistic regression predicting the better route, and LinUCB with SMS-oriented features.

**Table V. Pooled test results (difference and 95% interval are relative to the threshold router)**

| Router | Reward | Mean cost | Security recall | Difference [95% interval] |
|---|---|---|---|---|
| Oracle (upper bound) | 0.9716 | 1.24 | 0.905 | — |
| Confidence threshold (tuned) | **0.9208** | 2.53 | 0.702 | reference |
| TF-IDF router | 0.9144 | 1.47 | 0.599 | −0.006 [−0.029, +0.011] |
| Always small | 0.9097 | 1.00 | 0.535 | −0.011 [−0.037, +0.010] |
| LinUCB | 0.9012 | 2.14 | 0.578 | −0.020 [−0.044, +0.001] |
| Always big | 0.8731 | 8.00 | 0.893 | −0.048 [−0.085, −0.002] |

The registered criterion, a learned router at least 0.03 above the best baseline with an interval above zero, was **not
met**. The comparison is unequal by design: the threshold router sees the small model's probability, and the learned routers
see only text. The threshold router itself captured about 18% of the headroom, and its advantage over always using the small
model is not established.

The registration included a further stage comparing a supervised and a reinforcement-learned language-model router. Its
spending condition was met (0.051 reward of headroom remained), but we chose not to run it, judging that a text-only router
on the same 0.6B base model faced the small model's own generalisation problem. That is a judgement, not a result.

### E. RQ4: Guarded self-training under label noise (registered, L7, L8†, L9†)

A TF-IDF model started from 500 labelled messages and was retrained from scratch after every 500 new labels. Each candidate
replaced the live model only if an acceptance rule passed on a guard set. Noise runs flipped 20% of stream labels at random
(simulated). A *harmful acceptance* is an accepted candidate whose test macro-F1 was more than 0.01 below that of the model
it replaced. Rules: **A**, guard log-loss and each class's recall within 0.01 on 100 items; **B**, the same within 0.001 on
1,000 trusted items; **C**, within 0.01 on 1,000 items; **R1000/R100**, accept if guard macro-F1 improves and the 5th
percentile of its paired-bootstrap difference is at least −0.01, on 1,000 or 100 items.

**Table VI. Final test macro-F1 (in brackets: stream orders with at least one harmful acceptance)**

| Block (orders) | Rule | Clean labels | 20% flipped |
|---|---|---|---|
| L7 (5) | Static, 500 labels | 0.689 | 0.689 |
| L7 | No guard | 0.949 | 0.780 |
| L7 | A | 0.949 (0) | 0.792 (2) |
| L8 (10) | No guard | 0.953 | 0.734 |
| L8 | A | 0.953 (0) | 0.792 (0) |
| L8 | B | 0.831 (0) | 0.689 (0) |
| L8 | C | 0.954 (2) | 0.689 (0) |
| L9 (20) | No guard | 0.953 | 0.745 |
| L9 | A | 0.952 (2) | 0.798 (1) |
| L9 | R1000 | 0.938 (0) | 0.790 (1) |
| L9 | R100 | 0.947 (1) | 0.752 (0) |

With clean labels, guarded retraining under rule A matched training on all labels at once (0.949, L7). With noisy labels, no
rule was both safe and productive. Rule B never accepted a harmful model only because it accepted none under noise; rule C
behaved the same under noise and made harmful acceptances on clean labels. The primary criterion of L9 failed because R1000
accepted one harmful first candidate (0.689 to 0.641).

The benefit of guarding under noise depended on the rule. Relative to no guard in the same block, rule A gained 0.012 (L7),
0.058 (L8) and 0.053 (L9); R1000 gained 0.045; R100 gained 0.007; and B and C *lost* 0.045. Blocks share data and some
stream orders, so these are not independent replications. In L7, most of rule A's mean gain came from one stream order.

### F. RQ5: A second model checks the training labels (registered, L14†)

This block reuses the Banking77 security view and rule A of V-E. After 500 labelled messages, 4,000 messages of familiar
intents arrive, followed by 1,236 of which half come from the seven unseen intents; the other 618 unseen-intent messages
form a *new-intent test*, alongside the *familiar test* (n = 2,799). A TF-IDF model is retrained after every 300 stream
messages, over 20 stream orders, with clean labels or 20% flipped. Four arms differ only in the labels used: **N**, every
label (the safeguard of V-E); **C**, labels that Foundation-sec agrees with; **CL**, Foundation-sec's own labels, ignoring
the user's; **S**, labels agreed by Qwen3-0.6B fine-tuned on the first 500 messages only.

**Gate.** Before the loop, Foundation-sec was measured on 1,000 held-back familiar messages (security recall 0.564, false-alarm
rate 0.0042) and on the 618 new-intent stream messages (recall 0.561, no false alarms). Both registered conditions held: the
expected share of correct "security" labels among those kept was 97% (bar 60%), and new-intent recall was at least 0.50,
narrowly, with a 95% interval of 0.488–0.632.

**Table VII. Label checking, means over 20 orders at the end of the stream**

| Labels | Arm | Familiar macro-F1 | New-intent macro-F1 | New-intent security recall | Familiar false-alarm rate | Orders with a harmful update |
|---|---|---|---|---|---|---|
| — | Static, 500 labels | 0.689 | 0.460 | 0.044 | 0.0015 | — |
| Clean | N | 0.940 | 0.944 | 0.858 | 0.0029 | 4 |
| Clean | C | 0.919 | 0.884 | 0.712 | 0.0024 | 2 |
| Clean | CL | 0.852 | 0.749 | 0.441 | 0.0013 | 1 |
| Clean | S | 0.689 | 0.460 | 0.044 | 0.0015 | 0 |
| 20% flipped | N | 0.806 | **0.827** | 0.591 | 0.0017 | 4 |
| 20% flipped | C | **0.879** | 0.781 | 0.508 | 0.0016 | 1 |
| 20% flipped | CL | 0.852 | 0.749 | 0.441 | 0.0013 | 1 |
| 20% flipped | S | 0.689 | 0.460 | 0.044 | 0.0015 | 0 |

Harmful updates are counted on the familiar test, as in V-E. All three criteria, for C against N with 20% flips, were
required:

- *Better:* met. C exceeded N by 0.073 familiar macro-F1 (95% interval 0.057 to 0.089), in 20 of 20 orders.
- *Safe:* **not met.** C accepted one harmful update (0.784 to 0.766).
- *Learns new intents:* met. C gained 0.321 new-intent macro-F1 over the static model, more than half the 0.485 gained by N
  with clean labels.

**Verdict as registered: the checked loop is not shown to work.** The following were reported without being criteria.

With 20% flips, 25% of the labels N trained on said "security", and 73% of those were wrong; C kept 77% of labels, of which
5.1% said "security" and 1.8% of those were wrong. C also rejected 43% of the *correct* new-intent security labels, because
the checker misses those messages. Accordingly C was below N on the new-intent test, by 0.046 (95% interval −0.094 to
+0.003; lower in 13 of 20 orders). On that smaller test C had a harmful update in 9 orders and N in none. With clean labels,
checking cost 0.021 familiar and 0.060 new-intent macro-F1. Using the checker's own labels was worse than checking the
user's on the familiar test (by 0.028, interval 0.013 to 0.042); on the new-intent test the difference, 0.032, was not
established. Arm S never updated: trained on 500 messages with about 28 security examples, its checker found 6% of familiar
and 1% of new-intent security messages, so S says nothing about a competent small checker.

**Second attempt (L15†, registered and run once, gate not passed).** Because the checker's weakness was missed security
messages (59% of familiar and 56% of new-intent security messages caught, from its saved L14 answers), we registered a
second attempt before running it: three fixed prompts (the original; a fuller banking definition; the fuller definition with
8 labelled examples from the cold start), one chosen on 1,000 fresh development messages, then a gate on 1,282 fresh
messages and the new-intent test (security recall at least 0.75 and 0.70, false alarms at most 2%). The fuller prompts caught
more on the development messages (recall 0.84; 0.95 once a stray end-of-message tag was removed after the fact) but raised
false alarms to 3.5% and 7.6%, above the 2% cap, so the rule chose the original prompt. On fresh data that prompt caught 55%
(95% interval 43% to 66%, 71 messages) of familiar and 59% (51% to 66%, 181 messages) of new-intent security messages: gate
not met, loop not run, line stopped. One prompt's answers all failed the registered first-word parser because they ended
with the literal text of an end-of-message token; this did not change the choice. In short, within the 2% false-alarm limit
we set, recall and false alarms moved together, and we did not find a briefing that caught more without raising false alarms.
The 2% limit is a judgment call; a different limit would be a new registration on new data.

### G. RQ6: Is a security specialist a worthwhile node? (registered, L16†)

In earlier blocks the security model was used on tasks it was not built for. After building the topic planner we also compared its
free-text answers with the general 7B model's on 40 AI-written security messages, judged by one AI judge: 17 wins against 23, not
shown better (exploratory). L16 therefore tests it on CTIBench, where a security model could be expected to help. Two comparisons
were registered: against Llama-3.1-8B-Instruct, the model it was built from (V1), and against Qwen2.5-7B-instruct, the strongest
general local model (V2). Prompts were the benchmark's own, temperature 0, with limits of 16 new tokens for multiple choice, 512
for CWE and 640 for CVSS; unparsed replies counted as wrong. A task *passed* if the paired bootstrap 95% interval (10,000
resamples over items) of the specialist minus the other model lay above zero and the gain was at least 0.02. V1 and V2 each
required multiple choice and the two CWE files pooled. To check for overlap with training data (C), the gain over the parent on
500 CVEs published after the specialist's release had to be positive and at least half its gain on CTI-RCM. The routing stage,
run only if V1 held, required at least 95% of CTIBench items to reach the specialist (R1) and at most 2% of held-out
non-security items (R2). The specialist would count as worthwhile only if V1, V2, C, R1 and R2 all held.

**Table VIII. Accuracy**

| Items (n) | Foundation-sec 8B | Llama-3.1-8B | Qwen2.5-7B |
|---|---|---|---|
| CTI multiple choice (2,500) | 0.636 | 0.475 | 0.626 |
| — cut-off replies replaced (see below) | 0.637 | 0.492 | 0.626 |
| CTI-RCM (1,000) | 0.704 | 0.573 | 0.596 |
| CTI-RCM-2021 (1,000) | 0.656 | 0.518 | 0.573 |
| Fresh 2026 CVEs, CWE (500) | 0.506 | 0.358 | 0.392 |
| MMLU held out, non-security (500) | 0.524 | 0.396 | 0.650 |

**Table IX. Registered comparisons (specialist minus other model)**

| Comparison | Gain | 95% interval | Result |
|---|---|---|---|
| vs. Llama, multiple choice | +0.161 | +0.140 to +0.182 | pass |
| vs. Llama, multiple choice, cut-off check | +0.146 | +0.124 to +0.167 | pass |
| vs. Llama, CWE pooled | +0.135 | +0.116 to +0.153 | pass |
| vs. Qwen, multiple choice | +0.010 | −0.009 to +0.029 | **no edge of 3 points** |
| vs. Qwen, multiple choice, cut-off check | +0.011 | −0.008 to +0.030 | **no edge of 3 points** |
| vs. Qwen, CWE pooled | +0.096 | +0.075 to +0.116 | pass |

The 16-token limit cut off 25 specialist and 163 Llama replies to multiple-choice items before any letter (a further 7 specialist
replies were complete but named no letter). After counting the cut-off ones,
and before any scoring, we added a check that asked every cut-off item again with 512 tokens; multiple choice had to pass both
ways. The label "no edge of 3 points" means the comparison failed although it had at least 0.8 power, at the observed rate of
disagreement, to detect a true gain of 0.03.

V1 held and V2 did not. C held: on the fresh CVEs the gain over the parent was 0.148 (95% interval 0.108 to 0.188), against 0.131
on CTI-RCM. On CVSS prediction, reported but not judged, the specialist's mean absolute error in base score was 1.88 against
Llama's 1.86 on the benchmark (difference interval −0.14 to +0.18) and 2.49 against 1.78 on the fresh CVEs (interval of the
difference 0.45 to 0.97, specialist worse). It gave no parsable vector for 6.0% and 11.4% of these (Llama 0.4% and 0%), each
counted as the maximum error, which may account for much of the second gap. Its lead over the parent on non-security MMLU (0.128)
means the advantage over the parent is not shown to be specific to security, although Llama gave no parsable letter on 29% of
those items under the 16-token limit, which the added check did not cover.

**Routing.** The routing stage was run after the first-stage result was known; it could not change the verdict. Through the mesh,
all 150 replies checked (50 per task) equalled the saved ones. The topic router, trained once at a threshold of 0.5, sent 99.7%
of 5,500 CTIBench items to the specialist (R1 met) but also 6.5% of 1,253 held-out non-security items (R2 **not met**): 14.8% of
MMLU questions, 2.7% of ordinary SMS, 2.4% of AI-written messages, 1.4% of Dolly instructions and no Banking77 query.

**Table X. Mixed stream, reported only (the two groups weighted equally)**

| Policy | Security items (5,000) | MMLU held out (500) | Equal weight |
|---|---|---|---|
| Routed mesh (specialist or Qwen) | 0.641 | 0.634 | 0.637 |
| Always Qwen2.5-7B | 0.586 | 0.650 | 0.618 |
| Always specialist | 0.641 | 0.524 | 0.582 |

**Verdict as registered: not shown** (V2 and R2 failed). The routed mesh scored 0.019 above always using the general model on
this equally weighted mix; no interval was computed, the weighting is ours, and this was not a criterion.

### H. RQ7: Routing only weakness mapping to the specialist (registered, L17†)

L16's registration said that after "not shown" the specialist line would stop. L17 **reopened it** with a narrower claim,
suggested by L16's results: that sending requests to map a vulnerability description to a weakness class to Foundation-sec,
and everything else to Qwen2.5-7B, is more accurate than Qwen alone without sending other requests to the specialist. L16's
verdict stands. Half of the 2,000 new CVEs were asked in the CTI-RCM prompt and half as a plain question. A TF-IDF topic router
was trained for this (threshold 0.02, the lowest keeping false routing on a development set at or below 1%). Criteria, all
required: (A) the specialist's gain on CWE accuracy has a paired bootstrap 95% interval above zero and is at least 0.02; (R1) at
least 95% of the CWE requests reach it in each form; (R2) at most 2% of non-CWE items do, and at most 5% of each source. The
routing criteria were run first, with no language model.

**Table XI. L17, 2,000 new CVEs**

| Prompt form | Foundation-sec 8B | Qwen2.5-7B | Gain [95% interval] |
|---|---|---|---|
| Both | 0.518 | 0.390 | +0.128 [0.105, 0.152] |
| CTI-RCM prompt | — | — | +0.117 [0.084, 0.150] |
| Plain question | — | — | +0.138 [0.105, 0.171] |

R1 was 1.000 in both forms and R2 0.0036 of 5,000 items. **Verdict: shown.** About half of the specialist's answers are still
wrong. The very low threshold with near-perfect recall says that CVE descriptions are easy to tell from these non-CWE items; the
latter contain no other request about a CVE, so the router is not shown to separate weakness mapping from other questions about
a vulnerability.

### I. RQ8: An automatically trained router against simpler ones (registered, L18)

The tool ran once on 1,600 labelled examples with three nodes: Qwen3-0.6B (fine-tuned by the tool; cost 1), Foundation-sec 8B
(cost 8) and Qwen2.5-7B (cost 8). The router was Qwen3-0.6B fine-tuned with mlx-lora to name the cheapest node that had
answered correctly in the bake-off. It was compared on 1,800 fresh items with a TF-IDF topic router, a skill-table bandit, the
best single node chosen on training and development data, and an oracle. Reward was correctness minus 0.3 × cost / 40 on the
1,200 graded items. Criteria, all required for the trained router: at least 95% of 600 security items to the specialist; at
most 2% of 1,200 other items to it; and reward above the best baseline by at least 0.02 with a paired bootstrap 95% interval
above zero.

**Table XII. L18, 1,800 test items**

| Router | Reward (1,200 graded) | Security to specialist | Other to specialist |
|---|---|---|---|
| Trained Qwen3-0.6B | 0.502 | 1.7% | 0.2% |
| TF-IDF topic router | 0.539 | 100% | 44.7% |
| Skill-table bandit | 0.533 | 0% | 0% |
| Best single node (small) | 0.453 | 0% | 0% |
| Oracle (upper bound) | 0.740 | — | — |

**Verdict: not shown.** The first and third criteria failed; the trained router's reward was 0.037 below the TF-IDF router's
(95% interval −0.068 to −0.007). The guard had rejected it during the run. Accuracy on the graded items for the fine-tuned small
node, Foundation-sec and Qwen2.5-7B was 0.500, 0.577 and 0.440 on CVEs in the CTI-RCM prompt, 0.413, 0.467 and 0.373 on CVEs
asked plainly, 0.367, 0.610 and 0.687 on MMLU, and 0.563, 0.607 and 0.673 on Banking77.

The TF-IDF router's threshold (0.02) had passed its development check, but the development data held no casual text: on the
test items it sent 96% of ordinary SMS messages, 81% of Dolly instructions, 1.3% of MMLU questions and no Banking77 query to the
specialist. Reward counted graded items only and so did not charge this. A likely cause of the trained router's failure is that
its labels came from the bake-off of the fine-tuned small node on the rows it had been fine-tuned on (security accuracy 0.624
there against 0.443 on development data); this was found after the run and was not tested.

Departures, all recorded in the project log: two code corrections made after registration and before any result existed (a
near-duplicate filter that removed most templated rows; a model reply loop treated as a server failure), and one correction to
the scoring script after all answers had been collected and before any test score was computed (row identifiers that differed by
surrounding whitespace). No model was asked anything again.

### J. After the registered runs: changes to the tool (exploratory)

None of the following was registered; each was prompted by results already seen.

- *A higher threshold.* With a threshold of at least 0.5, as the simple mode uses, a TF-IDF router trained on L18's split sent
  600 of 600 security items and 5 of 1,200 other items of the L18 test set to the specialist.
- *Writing style, not topic.* A simple-mode router whose security examples were all vulnerability descriptions routed its own
  held-out test correctly (330 of 330) but would have sent 1 of 2,000 CyberMetric security questions to the specialist.
- *A guard that could not be beaten.* After 55 of those questions were returned as feedback, the retrained router, which would
  have taken 1,035 of the other 1,945, was rejected: the live router already scored 1.000 on the fixed guard set. The tool now
  keeps about 30% of feedback texts for the guard set and never trains on them. Replaying the same 55 items, the retrained
  router was accepted and took 798 of the 1,945; on L18's test items it sent 2 of 1,200 non-security items to the specialist.
  This replay reuses the data that exposed the fault and is not evidence of how well the change generalises.

### K. Adaptation to a rule change (synthetic data, registered, L2†–L4†)

These results use synthetic, unverified labels and should be read as a behaviour check only. A hashing n-gram linear learner
received feedback after a rule change in two domains. Guarded online updates raised accuracy on the changed finance cases
from 0.33 to 0.86 (criterion met) but accepted no update in the SAM licensing domain (0.18 unchanged). Unguarded SAM
updates reached 0.73 while guard-set accuracy fell from 0.63 to 0.46. Adding replay did not meet the SAM criterion (0.20).
Our first explanation, that old guard labels conflicted with the new rule, was checked and found to be wrong; interference
between shared features is a likely but untested cause. Fine-tuning Qwen3-0.6B on these tasks passed a development-set
criterion after a second attempt but scored below the majority-class accuracy on held-out rule families.

[WRITER: if the synthetic labels are not hand-checked before submission, move this subsection to an appendix or delete it.]

### L. Reproducibility across training libraries (registered, L12, L13†)

The same data and hyperparameters were used to train the SMS model with two libraries (mlx-lora and a PyTorch/PEFT
implementation). Untrained scorers agreed on 97 of 100 decisions (bar 98). Trained adapters agreed on 87 of 100, with guard
accuracy 0.97 against 0.84; both agreement criteria failed. Rescoring in 32-bit precision (0.84) and training in 32-bit
precision (0.83) did not close the gap, while a second PEFT seed scored 0.90 and a second mlx-lora seed 0.92. With two or
three runs per library on 100 items, we can show neither equivalence nor a difference. [WRITER: candidate for an appendix.]

### M. RQ9: Official definitions in the request (registered, P2-CWE)

L17's specialist still got about half of the weaknesses wrong. Development runs on 200 other CVEs (not a result) suggested that
giving the model candidate CWEs with their MITRE definitions helped more than bare IDs or past examples (101 plain, 107 IDs,
117 examples, 123 definitions of 200). A final test was registered before it was run: 400 unused 2026 CVEs drawn after removing
every identifier and duplicate description used earlier; Foundation-sec 1.1 8B asked each CVE twice at temperature 0, plain and
with the ten candidates a TF-IDF logistic-regression classifier (trained on 2022-2024 CVEs) ranked highest, each with its
definition. Pass: gain of at least 0.03 and a paired bootstrap 95% interval (10,000 resamples) above zero. One run.

**Table XIII. P2-CWE, 400 new CVEs**

| Request | Accuracy | By prompt form (CTI-RCM / plain) |
|---|---|---|
| Plain | 0.483 | 0.460 / 0.505 |
| With definitions | 0.628 | 0.590 / 0.665 |
| Gain [95% interval] | +0.145 [0.100, 0.190] | |
| Classifier alone (reference) | 0.555 | |

**Verdict: shown, for this model and task.** In mesh terms, a cheap node narrows the options and the specialist makes the call; together they beat each
alone. Putting retrieved definitions into a request is a form of retrieval-augmented prompting [CITATION NEEDED: retrieval-augmented generation, e.g. Lewis et al., 2020]
and we do not claim the technique as new. The classifier's top ten held the official ID for 0.830.

**The shipped version and a general model (registered, P2-CWE2).** The tool ranks candidates with a numpy ranker, not the classifier above. On 400 further new CVEs:

| Setup | Accuracy |
|---|---|
| Foundation-sec, plain | 0.483 |
| Foundation-sec, shipped shortlist and definitions | 0.588 |
| Qwen2.5-7B, the identical prompt | 0.545 |
| Shipped shortlist alone | 0.355 |

The shipped version passed: +0.105 [0.060, 0.150] over the plain request. Whether the specialist matters was **not shown**: Foundation-sec was ahead of Qwen2.5-7B
by 0.043 [0.000, 0.088], an interval that neither excludes zero nor lies within 0.03 of it. Labels are NVD's own and noisy; the two blocks use different CVEs, so their
accuracies for the two rankers are not a paired comparison.

## VI. Discussion

**Check the cheap baseline first, and check which baseline.** TF-IDF matched the 8B security model's accuracy on the small
SMS test and tied the fine-tuned model on 77-way intent classification. It was less accurate than the fine-tuned model on
the larger SMS set and on the security view, and became over-confident on unseen intents. The verdict on the fine-tuned
model's unseen-intent advantage changed with the TF-IDF configuration.

**Route on the probability you already have.** In our shift experiment, a one-parameter threshold on the small model's
probability was not beaten by routers that read only text. This does not show that learned routing cannot help: a router
that also receives that probability is the natural next design, and it was not tested.

**Headroom is a precondition worth measuring.** Computing an oracle's advantage before training any router ruled out one
dataset at negligible cost and sized the opportunity on another.

**A guard set is not a safety guarantee.** Strict rules avoided harm by refusing to learn; looser rules learned and
occasionally accepted a worse model, in V-F even when every label was correct. A system that retrains automatically should
keep versions and allow rollback.

**A label filter inherits the filter's blind spots.** A second model removed most wrong "security" labels without adding
false alarms, which helped under noise. It also removed correct labels for messages it did not recognise, which are the ones
a retrained model most needs after a shift. Any such check should report what it rejects, by class and under shift, and not
only the final score. Whether a filter that treats unfamiliar messages differently avoids this was not tested.

**A specialist has to beat the best generalist, not only its parent.** The security model's advantage over the model it was built
from was large and held on newer vulnerabilities, but a general 7B model of a different family matched it on multiple-choice
questions and was clearly better on other questions. Its remaining advantage was in mapping descriptions to weakness classes.
Routing to it for that task alone was a hypothesis suggested by these results; a new registered test then supported it (V-H).

**A development set without a kind of text cannot protect against it.** In L18 a very low router threshold passed its check
because no casual text was in the development data, and the same lesson recurred when all security examples were of one writing
style (V-J). Routing scores on held-out items of the same sources say little about new ones.

**A fixed guard can stop learning.** Once the live model is perfect on it, no candidate can be accepted, however much better it
is on new kinds of request.

## VII. Threats to Validity

*Construct.* The reward weights and cost units were chosen by hand. The Banking77 "security" grouping is ours, and mapping
it to a scam-detection reward is an analogy.

*Internal.* The small models in the cross-fitted study used one seed per fold. LinUCB's features were designed for SMS scams,
so its result mainly shows that they do not transfer. The learned routers did not receive the confidence the threshold used.
The TF-IDF router's tuned decision threshold fell at the edge of its grid in five of six folds. The label check used one prompt,
and its small-model arm failed to learn. Registrations are internal to the project repository.

*Statistical.* Early SMS test sets are small (n = 100–120). Security recall in the routing study rests on six intents. Several
blocks are single runs. The 20 orders of V-F reuse the same messages, so their intervals understate uncertainty, and both of
its test sets had been scored in earlier blocks.

*External.* Two datasets, one small-model family, one escalation model with untuned prompts, one machine. Label noise was
random and simulated; real feedback is likely to be biased and sparse, and harder to filter. Synthetic labels were not hand-verified. No claim is
made about production traffic.

*Specialist test (V-G).* One run per model; intervals reflect sampling of items only. The three models are quantised and two
runtimes were used. CTIBench may overlap training data; the fresh set is small and its database labels are noisy. During the
specialist's run its server's prompt cache was switched off for part of the reported-only CVSS set; the laptop also lost power
during two runs, which resumed from cached replies without a check that replies were bitwise identical. The router's security and
non-security examples come from different sources, so it may separate sources as much as topics, and multiple-choice format was
its main confusion. These tasks test knowledge about vulnerabilities, not finding them in source code.

*Follow-up and end-to-end tests (V-H to V-J).* L17 reopened a line closed by L16's stop rule, after its results were known.
Its negatives hold no other question about a CVE. L18 is one run with one seed; its router labels were affected as described in
V-I, and its scoring script was corrected after the answers existed. The observations in V-J are exploratory, reuse data already
seen, and rest on one security dataset.

*Scope.* No reinforcement-learned router was evaluated. A training pipeline for one was later exercised on toy tasks only and
produced no result.

## VIII. Conclusion

At the small end of the model scale, we found value in cheap-first cascades on in-distribution data and in measuring routing
headroom before training a router. We did not find that cheap learned routers beat a tuned confidence threshold under intent
shift, or that any tested acceptance rule made retraining under noisy labels both safe and productive. Having a second model
veto training labels improved accuracy under random label noise but failed our safety criterion and slowed learning of new
intents. A security-specialised model beat its parent on threat-intelligence tasks but was not shown to be worth adding
beside a strong general model: it did not beat that model on multiple-choice questions, and our router sent it too many other
requests. For weakness mapping alone, a follow-up showed a gain from routing to it. A small language-model router trained
automatically did not learn to do so. Next steps are a
router that sees the small model's probability, a second real dataset with natural distribution shift, a stronger escalation
model and real, rather than simulated, feedback.

## Data and Code Availability

SMS data [11] and Banking77 [10] are public under CC BY 4.0. CTIBench [16] is distributed under CC BY-NC-SA 4.0; we do not
redistribute it. **[AUTHOR: state whether and where the code, registrations and
result files will be released; the repository is not currently published.]**

## Use of AI Tools

**[AUTHOR: complete according to the venue's policy. Code, experiment scripts, the project log and this draft were prepared
with AI assistance; llama3.1:8b wrote the text of the synthetic datasets.]**

## References

[1] P. Belcak, G. Heinrich, S. Diao, Y. Fu, X. Dong, S. Muralidharan, Y. C. Lin, and P. Molchanov, "Small language models are the future of agentic AI," arXiv:2506.02153, 2025.
[2] L. Chen, M. Zaharia, and J. Zou, "FrugalGPT: How to use large language models while reducing cost and improving performance," *Trans. Mach. Learn. Res.*, 2024 (arXiv:2305.05176).
[3] D. Ding *et al.*, "Hybrid LLM: Cost-efficient and quality-aware query routing," in *Proc. ICLR*, 2024.
[4] I. Ong, A. Almahairi, V. Wu, W.-L. Chiang, T. Wu, J. E. Gonzalez, M. W. Kadous, and I. Stoica, "RouteLLM: Learning to route LLMs from preference data," in *Proc. ICLR*, 2025.
[5] H. Zhang, T. Feng, and J. You, "Router-R1: Teaching LLMs multi-round routing and aggregation via reinforcement learning," in *Proc. NeurIPS*, 2025.
[6] L. Li, W. Chu, J. Langford, and R. E. Schapire, "A contextual-bandit approach to personalized news article recommendation," in *Proc. WWW*, 2010, pp. 661–670.
[7] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, PMLR vol. 70, 2017, pp. 1321–1330.
[8] E. J. Hu *et al.*, "LoRA: Low-rank adaptation of large language models," in *Proc. ICLR*, 2022.
[9] A. Yang *et al.*, "Qwen3 technical report," arXiv:2505.09388, 2025.
[10] I. Casanueva, T. Temčinas, D. Gerz, M. Henderson, and I. Vulić, "Efficient intent detection with dual sentence encoders," in *Proc. 2nd Workshop on NLP for Conversational AI*, 2020, pp. 38–45.
[11] S. Mishra and D. Soni, "SMS phishing dataset for machine learning and pattern recognition," Mendeley Data, v1, 2022, doi: 10.17632/f45bkkt8pr.1.
[12] X. Luo *et al.*, "Agent Lightning: Train any AI agents with reinforcement learning," arXiv:2508.03680, 2025.
[13] C. E. Brodley and M. A. Friedl, "Identifying mislabeled training data," *J. Artif. Intell. Res.*, vol. 11, pp. 131–167, 1999, doi: 10.1613/jair.606.
[14] C. G. Northcutt, L. Jiang, and I. L. Chuang, "Confident learning: Estimating uncertainty in dataset labels," *J. Artif. Intell. Res.*, vol. 70, 2021, doi: 10.1613/jair.1.12125.
[15] S. Weerawardhena *et al.*, "Llama-3.1-FoundationAI-SecurityLLM-8B-Instruct technical report," arXiv:2508.01059, 2025.
[16] M. T. Alam, D. Bhusal, L. Nguyen, and N. Rastogi, "CTIBench: A benchmark for evaluating LLMs in cyber threat intelligence," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2024 (arXiv:2406.07599).
[17] A. Grattafiori *et al.*, "The Llama 3 herd of models," arXiv:2407.21783, 2024.
[18] A. Yang *et al.* (Qwen Team), "Qwen2.5 technical report," arXiv:2412.15115, 2024.
[19] D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt, "Measuring massive multitask language understanding," in *Proc. ICLR*, 2021 (arXiv:2009.03300).
[20] N. Gupta, H. Narasimhan, W. Jitkrittum, A. S. Rawat, A. K. Menon, and S. Kumar, "Language Model Cascades: Token-level uncertainty and beyond," arXiv:2404.10136, 2024.
[21] P. Aggarwal *et al.*, "AutoMix: Automatically Mixing Language Models," in *Proc. NeurIPS*, 2024 (arXiv:2310.12963).
[22] M. J. Zellinger, R. Liu, and M. Thomson, "Cost-Saving LLM Cascades with Early Abstention," arXiv:2502.09054, 2025.
[23] Y. Dou, S. Lian, and S. Li, "Conformal Cascade: Distribution-Free Accuracy Guarantees for Multi-Tier LLM Inference," arXiv:2607.25018, 2026.
[24] Y. Wu, S. Wu, Y. Tao, Y. Li, and A. D. Sarwate, "From Deferral to Learning: Online In-Context Knowledge Distillation for LLM Cascades," arXiv:2509.22984, 2025.
[25] C. Zhang *et al.*, "Confidence-Calibrated Small-Large Language Model Collaboration for Cost-Efficient Reasoning," in *Proc. EACL*, 2026 (arXiv:2603.03752).
[26] Q. J. Hu *et al.*, "RouterBench: A Benchmark for Multi-LLM Routing System," arXiv:2403.12031, 2024.
[27] H. Li *et al.*, "LLMRouterBench: A Massive Benchmark and Unified Framework for LLM Routing," arXiv:2601.07206, 2026.
[28] Y. Li, "Rethinking Predictive Modeling for LLM Routing: When Simple kNN Beats Complex Learned Routers," arXiv:2505.12601, 2025.
[29] Y. Lu *et al.*, "The Routing Plateau: Understanding the Accuracy Limits of LLM Routers," arXiv:2606.07587, 2026.
[30] S. Wang, J. White, S. Allahyar, D. Atreja, U. Zaratiana, and K. Zhang, "Dynamic LLM Routers are Often Misguided," arXiv:2610.02762, 2026.
[31] I. F. Shihab, A. S.-A. M. M.-I. A. Ahsan, and M. N. Swaqeeb, "Opportunity Is Not Realizability: Selection-Valid Diagnostics for Multi-LLM Routing," arXiv:2608.08265, 2026.
[32] Y. Geifman and R. El-Yaniv, "Selective Classification for Deep Neural Networks," in *Proc. NeurIPS*, 2017 (arXiv:1705.08500).
[33] M. Xiong *et al.*, "Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs," in *Proc. ICLR*, 2024 (arXiv:2306.13063).
[34] J. Shen, "Provable Limits and Certified Deferral for Verbalized Uncertainty in Small Language Models," in *Proc. MIWAI*, 2026, to appear (arXiv:2608.05064).
[35] N. Tihanyi, M. A. Ferrag, R. Jain, T. Bisztray, and M. Debbah, "CyberMetric: A benchmark dataset based on retrieval-augmented generation for evaluating LLMs in cybersecurity knowledge," in *Proc. IEEE Int. Conf. Cyber Security and Resilience (CSR)*, 2024, pp. 296–302, doi: 10.1109/CSR61664.2024.10679494.
[36] Cisco Foundation AI, "Foundation-Sec-1.1-8B-Instruct," model card. [Online]. Available: https://huggingface.co/fdtn-ai/Foundation-Sec-1.1-8B-Instruct (accessed Dec. 5, 2026).
[37] B. Yuan, Y. Chen, Y. Zhang, and W. Jiang, "Hide and Seek in Noise Labels: Noise-Robust Collaborative Active Learning with LLM-Powered Assistance," arXiv:2504.02901, 2025.
[38] L. Ye, A. Shah, C. Zhang, and S. Chava, "Calibrating Pre-trained Language Classifiers on LLM-generated Noisy Labels via Iterative Refinement," in *Proc. KDD*, 2025 (arXiv:2505.19675).
[39] M. M. Rahman and C. Caragea, "LLM-Guided Co-Training for Text Classification," arXiv:2509.16516, 2025.
[40] H. Asano, T. Kozuno, and Y. Baba, "Self Iterative Label Refinement via Robust Unlabeled Learning," in *Proc. NeurIPS*, 2025 (arXiv:2502.12565).
[41] S. Yan *et al.*, "Positive-Congruent Training: Towards Regression-Free Model Updates," in *Proc. CVPR*, 2021 (arXiv:2011.09161).
[42] J. Echterhoff *et al.*, "MUSCLE: A Model Update Strategy for Compatible LLM Evolution," arXiv:2407.09435, 2024.
[43] J.-P. Cacioli, "Beyond the Mean: Within-Model Reliable Change Detection for LLM Evaluation," arXiv:2604.27405, 2026.
[44] A. Hannun, J. Digani, A. Katharopoulos, and R. Collobert, "MLX: Efficient and flexible machine learning on Apple silicon," software, 2023. [Online]. Available: https://github.com/ml-explore
[45] M. Conover *et al.*, "Free Dolly: Introducing the world's first truly open instruction-tuned LLM," Databricks blog, 2023. [Online]. Available: https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm
[46] National Institute of Standards and Technology, "National Vulnerability Database." [Online]. Available: https://nvd.nist.gov [WRITER: confirm the access date.]
[47] T. A. Almeida, J. M. G. Hidalgo, and A. Yamakami, "Contributions to the study of SMS spam filtering," in *Proc. 11th ACM Symp. Document Engineering*, 2011, pp. 259–262, doi: 10.1145/2034691.2034742.

## Appendix: Registered criteria and verdicts

| Block | Question | Criterion (short) | Verdict |
|---|---|---|---|
| L2† | LoRA on synthetic rules | dev macro-F1 ≥ TF-IDF, all labels predicted | Met (both domains) |
| L3 | Guarded adaptation | drift gain ≥ 0.15, guard within 0.03 | Finance met; SAM not met |
| L4† | Replay | as L3 plus no loss on other items | Finance met; SAM not met |
| L5 | LoRA vs TF-IDF | 77-way ≥ 0.888; unseen F1 ≥ 0.685 | First not met; second met |
| L6 | TF-IDF-first cascade | accuracy and unseen-F1 bars | Both met |
| L7 | Guarded retraining | learns; never worse; beats no guard | Met; **not met**; met |
| L8† | Stronger guard | never worse; learns; beats no guard | Met; met; **not met** |
| L9† | Paired-bootstrap rule | never worse; near unguarded when clean; beats no guard | **Not met**; met; met |
| L10 | Three seeds | every seed ≥ 0.685; 77-way verdict; test ≥ 0.986 | Met; tied; met |
| L11† | Five seeds | same | Met; tied; met |
| L12 | Library agreement | A1, A2, B1, B2 | Not met, met, not met, not met |
| L13† | Gap diagnostic | D1, D2 ≥ 0.94; D3 seed gap > 0.05 | Not met, not met, met |
| M1 | Headroom gate | ≥ 0.05 | Passed |
| M2 stage 0 | Cross-fitted headroom | pooled ≥ 0.05; ≥ 0.03 in 4 of 6 folds | Passed |
| M2 stage 1 | Learned beats baseline | ≥ +0.03, interval above 0 | **Not met** |
| M2 stage 2 | Supervised vs RL router | — | Not run |
| L14† stage 0 | Is the checker accurate enough? | kept "security" labels ≥ 60% correct; new-intent recall ≥ 0.50 | Passed (second narrowly) |
| L14† stage 1 | Checked labels vs safeguard | better by ≥ 0.02; no harmful update; learns new intents | Met; **not met**; met. Overall **not shown to work** |
| L15† gate | Fuller checker prompt on fresh data | recall ≥ 0.75 familiar, ≥ 0.70 new; false alarms ≤ 2%; kept labels ≥ 60% correct | **Not met** (0.55, 0.59); loop not run |
| L16† stage 1 | Security specialist on CTIBench | beats parent (V1) and general 7B (V2) on multiple choice and CWE by ≥ 0.02; fresh-CVE check (C) | Met; **not met**; met. Overall **not shown** |
| L16† stage 2 | Topic router | ≥ 95% of CTIBench items to specialist (R1); ≤ 2% of non-security (R2) | Met; **not met** |
| L17† | Route weakness mapping only to the specialist | gain ≥ 0.02, interval above 0 (A); ≥ 95% of CWE requests (R1); ≤ 2% of others (R2) | **All met** |
| L18 | Automatically trained language-model router | ≥ 95% of security to specialist; ≤ 2% of others; reward ≥ +0.02 over best baseline, interval above 0 | **Not met**, met, **not met**. Overall **not shown** |
