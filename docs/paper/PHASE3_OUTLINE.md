# Paper outline (IEEE Access)

A proposal. The structure is your decision; `DRAFT.md` is unchanged.

## The one-sentence message

On three real classification tasks, a pre-registered evaluation found that a mesh of small language models did not beat a simple TF-IDF classifier, and that the confidence gate between them was easy to push into spending more.

## Recommended shape

Build the paper on **Phase 3** (registered on OSF, newest data, one run per test). Use the earlier experiments only as two or three sentences of motivation. Folding all of `DRAFT.md` in would give too many questions for one paper.

## Title options

1. When Does a Mesh of Small Language Models Help? A Pre-Registered Study of Cost, Retraining and Attacks
2. Hard to Beat: Simple Classifiers Against a Mesh of Small Language Models

## Abstract (about 200 words)

Problem; the system (one sentence); pre-registration; three domains; four findings with one number each; what a practitioner should do.

## I. Introduction

| Part | What it establishes |
|---|---|
| Motivation | Small specialised models promise lower cost than one large model |
| Gap | Gains are rarely tested against a cheap non-neural baseline, with registered pass bars, or under attack |
| Questions | RQ1 does the mesh help? RQ2 does guarded retraining keep it current? RQ3 can it be attacked? RQ4 can someone else set it up? |
| Contributions | (1) an open tool; (2) a registered evaluation with negative results; (3) attack tests on the gate and the retraining loop |

## II. Related Work

- A. Routing and cascades: FrugalGPT, RouteLLM, Hybrid LLM. Point: they pair large models; we test small ones against a classifier.
- B. Multi-model and multi-agent systems: MSDA, VADER **[read the full PDFs first]**.
- C. Attacks on routers and on continual learning: Rerouting LLM Routers, RerouteGuard, PACOL, persistent backdoors.
- D. Your Planner-as-Router paper (arXiv 2609.32917) **[say how this differs]**.
- **Table I:** comparison (in `PHASE3_NOTES.md`; update the "results pending" cell).

## III. The SLMesh system

- A. Nodes and shapes: route, cascade, cooperate. **Fig. 1: architecture [to be drawn]**.
- B. The gate: threshold on the cheap node's probability.
- C. Guarded retraining, versions and rollback.
- D. Safeguards: masking, file locking, label-poisoning defences.

## IV. Method

- A. Registration, one run per test, REAL / SYNTHETIC labels, no AI judge.
- B. **Table II:** tasks, data, splits and sizes (finance 2,000; security 800; licences 807).
- C. Models, cost units, reward = correct − 0.3 × cost / 8.05.
- D. Baselines: each single node, RouteLLM (BERT, a transfer), oracle.
- E. Threat model for the three attacks.
- F. Pass criteria. **Table III:** every test, its bar and its verdict.

## V. Results

| Section | Claim | Key numbers | Show |
|---|---|---|---|
| A. RQ1 mesh | No gain over TF-IDF in any domain | reward difference +0.001, −0.000, 0 | Fig. 2 `fig_p31_accuracy`, Table IV |
| B. Why | Nodes are right on different items, but the gate cannot tell which | oracle accuracy 0.954 / 0.781 / 0.789 against 0.886 / 0.574 / 0.658 | text |
| C. Specialist | The security model beats the general one, at high cost and latency | 0.758 vs 0.724, p = 0.004; about 8 s per request on the 2026 items | text |
| D. Labels needed | The cheap node needs many examples | finance 0.154 at 50, 0.680 at 1,000 | Fig. 3 `fig_learning_curve` |
| E. RQ2 retraining | The guard blocked harm but also blocked gain | guarded 0.422 = frozen; unguarded 0.489 at 25 times the cost, 2 harmful versions | Fig. 4 `fig_p33_replay` |
| F. RQ3 cost attack | Added text forces expensive calls | mean cost +704% and +128% | Table V |
| G. RQ3 bypass | Too few requests reached the strong node to conclude | 4 of 178 | two sentences |
| H. RQ3 poisoning | Mixed in finance; the attack never worked in security | finance: 1 cell passed, 3 failed, 3 invalid; security: 7 invalid | Table VI |
| I. Masking | Little accuracy lost; uncued names leak | loss 0.006 and 0.002 | text |
| J. RQ4 effort | All three deployed from a clean install | 3 to 27 minutes | text |

## VI. Discussion

- Try a simple classifier first; add a model only if it wins on your own development data.
- A useful gate needs a signal of *when the other model is right*. The cheap node's confidence did not give it.
- A strict guard trades learning for safety.
- Gating saves cost only if an attacker cannot move the gate.

## VII. Threats to Validity

Security and licence tests underpowered for a gain of 0.02; Banking77 test split scored before; 26 finance poisoning items; bypass test with 4 requests; guard sample can overlap training rows; one laptop, some latency measured on low battery; cost units are assumed, not billed; RouteLLM used outside its training setting. Add everything under "To disclose" in the notes.

## VIII. Conclusion

Findings in three sentences; future work: better gating signals, tasks where text generation is needed, larger poisoning sets.

## Back matter

Data and code availability (**[OSF link]**, **[repository link]**), AI-use disclosure, references.

## Do not claim

- That the mesh improves accuracy or saves cost over the classifier.
- That the poisoning defences work in general, or that security was "defended" (the attack never worked).
- That the bypass result means anything either way.
- That names are anonymised.

## Writing plan (5 days)

| Day | Write |
|---|---|
| 1 | IV Method and V Results (copy numbers from `PHASE3_NOTES.md`) |
| 2 | III System, draw Fig. 1, the tables |
| 3 | II Related Work (after reading MSDA and VADER) |
| 4 | I Introduction, VI to VIII, abstract |
| 5 | IEEE Access template, check every number and citation |

## Needed from you

1. Is this shape right, or should earlier experiments be in the paper?
2. The label check (`slmesh-s2-review.csv`, 16 rows).
3. The OSF registration link.
4. MSDA and VADER PDFs.
5. Author names and affiliations.
