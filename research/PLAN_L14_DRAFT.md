# DRAFT: Block L14, a mesh node that checks another node's training labels

**Status: DRAFT, 2026-11-29. Not registered, no code written, nothing run.** On approval it is appended to `PLAN.md` and
committed before any script runs. After that, one run, no setting changes after seeing results.

Disclosure: motivated by the failures of L7 to L9 and by a design idea from the author. Both Banking77 test sets have been
scored in earlier blocks (L5 to L11, M1), so they are not fresh.

## 1. Question
Under wrong user labels, does retraining on only the labels that a second node agrees with beat the current safeguard,
without accepting harmful models, and can it still learn new intents?

## 2. Dataset: Banking77 security view (REAL; the security grouping is ours)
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

## 3. Stage 0: can Cisco check these labels? (gate)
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

## 4. Stage 1: the loop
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

## 5. Measures (per arm, noise level and order)
- Final macro-F1, security recall and **false-alarm rate** on the stable test and on the drift test, and each over the stream.
- Of the kept labels: share kept, **class balance**, share wrong in each class, and share of correct new-intent security
  labels that were rejected.
- Candidates accepted and rejected; harmful acceptances on each test.

A **harmful acceptance** is an accepted candidate whose stable-test macro-F1 is more than 0.01 below the model it replaced
(the L7 to L9 definition). The same count on the drift test is reported, not judged: 618 messages make it noisy.

## 6. Success rule (primary: C against N, 20% flipped labels)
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

## 7. What could make it fail (stated in advance)
- Cisco fails the gate.
- It rejects correct new-intent labels, so C learns drift worse than N.
- The 100-item guard has no new-intent items and may block drift updates in every arm.
- S2 allows no harmful update at all; earlier rules had 0 to 2 per 20 orders.
- Random flips are easier to filter than real user mistakes, which would remain untested.

## 8. Cost and order of work
Local only: no download (the Cisco model file is already on this Mac) and no GPU rental.
Cisco answers about 6,200 messages: roughly 2 to 19 hours at 1 to 11 s each; stage 0 measures the real rate. Run it alone
(no MLX training at the same time). The S checker trains in minutes; the TF-IDF loops take about as long as L9's.

1. Approve this draft. 2. Append it to `PLAN.md`; commit. 3. Write `cisco_gate_l14.py` and `checked_loop_l14.py` with tests;
commit. 4. Run stage 0 once. 5. Only if the gate passes, run stage 1 once. 6. Record the result, pass or fail.

## 9. Paper
A pass would support: "one node in a mesh can filter the training labels of another". Label filtering with a second model
is likely to have prior work, which must be searched and cited before any novelty claim. Agent Lightning stays out of this
block; it is kept for later, for cases where only an accept or undo signal is known.
