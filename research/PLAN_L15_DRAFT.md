# DRAFT: Block L15, can a better-briefed Cisco node check training labels? (second attempt)

**Status: DRAFT of 2026-12-01. Not registered, nothing run. It becomes binding only when approved and appended to
`PLAN.md`.**

## 0. Disclosure (goes into the paper whatever happens)
- This is a **follow-up motivated by the L14 result** (verdict: not shown to work). It is the second attempt at the same idea.
  A pass must be reported as "failed first, passed on the second attempt", never as a first try.
- The change below was motivated by looking at Cisco's saved L14 answers by message type (2026-11-30). With the L14 prompt it
  caught 184 of 310 familiar "security" messages (59%) and 101 of 180 on the new intents (56%); direct-debit messages
  31%, lost-phone messages 49%. It rarely raised false alarms (0.4%). The weakness was **missed security messages**, not
  false alarms: it rejected 43% of correct new-intent security labels.
- **Not fresh:** L14's streams A and B, its orders, noise draws and both Banking77 test sets were already used and
  scored in earlier blocks. Stage 2 reuses them on purpose, so that it is paired with L14. What is fresh to this
  checker is listed in section 2; the checker's prompt is chosen only on data that no L14 run touched.

## 1. Question
Does giving the Cisco node a banking-specific briefing (a fuller definition, and a few labelled examples) fix its missed
security messages enough that the checked loop is better than the current safeguard, safe, and still learns new intents?

## 2. Data (Banking77 security view; the security grouping is ours)
Reproduced with `cisco_gate_l14.split_sets` and `checked_loop_l14`'s stream B draw (random_state 17), then counted:

| Set | Source | Size (security) | Use |
|---|---|---|---|
| DEV | `unused_train` minus stream B's 618, stratified, seed 18 | 1,000 (about 56) | Choose the prompt |
| CONFIRM | the rest of that pool | 1,282 (about 71) | Gate: familiar intents, never seen by any run |
| Drift test | the L14 drift-test half (Cisco has never answered it; its answers have not been looked at) | 618 (181) | Gate: new intents |
| Streams A, B, cold start, guard, stable test, drift test | exactly as L14 | as L14 | Stage 2 |

Pool check: 8,400 train rows, 500 + 1,000 + 4,000 used, 2,900 unused, 618 of those in stream B, **2,282 fresh (127 security)**.
Security is only 5.5% of the data, so recall estimates on CONFIRM are wide (about ±0.11); intervals are reported.

## 3. Stage 0: choose a prompt (development; no pass or fail)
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

## 4. Stage 1: gate on the chosen prompt (fresh data)
All four needed:
- **G1** share of kept "security" labels that are correct, by the L14 formula (p 0.0554, 20% flips) with r and f measured on
  CONFIRM: at least 0.60.
- **G2** security recall on CONFIRM at least 0.75 (L14: 0.56).
- **G3** security recall on the drift test at least 0.70 (L14: 0.56).
- **G4** false-alarm rate at most 0.02 on CONFIRM and on the drift test.

The recall levels are judgment calls: at 0.56 the check rejected 43% of correct new-intent labels; 0.70 would cut that to
about 30%. If any fails, L15 stops and the result is reported. No other prompt or checker is tried without a new registration.

## 5. Stage 2: the loop (only if the gate passes; one run)
Identical to L14 section 4: TF-IDF retrained every 300 labels on the cold start plus kept labels, guard rule A (tol 0.01),
orders 0 to 19, noise 0 and 20%.

| Arm | Retraining labels |
|---|---|
| **N** | every user label: **L14's stored results are reused** (nothing changes for this arm) |
| **C15** (primary) | user labels the chosen prompt agrees with |
| **CL15** | the chosen prompt's own verdicts, user labels ignored |

The L14 arms C and CL (old prompt) stay as stored, for a paired reading of C15 against C. The L14 small-model arm S is not
repeated (it never updated). Cached per-run results, as in L14: 80 new runs.

## 6. Success rule (C15 against N, 20% flipped labels)
All four, the first three exactly as in L14:
- **S1** mean paired difference in final stable-test macro-F1 at least +0.02, 95% interval above 0.
- **S2** no harmful acceptance in any of the 20 orders (kept strict: loosening it after L14's failure would move the goalposts;
  note that N itself had 4 of 20 orders with one).
- **S3** drift-test gain over static at least half of N's clean-label gain (clean gain must be at least 0.05, else untested).
- **S4 (new, from L14's weak spot)** drift-test macro-F1, C15 minus N, at least -0.02. (L14's C was -0.046.)

Reported either way: C15 against C; CL15 within 0.01 of C15 means user labels add nothing; price of checking with clean
labels. If S1 to S4 do not all hold: **not shown to work**, and this line of work stops.

## 7. What could still make it fail
- Recall stays too low even with the fuller prompt (gate fails).
- 127 fresh security messages give a loose recall estimate: a gate pass can be luck, a gate fail can be unlucky.
- S2 allows no harmful update; earlier rules had 0 to 4 per 20 orders.
- The guard has no new-intent items and may block drift updates in every arm.
- Random flips are easier to filter than real user mistakes; real mistakes remain untested.
- The prompt was written after looking at L14 misses, so selection on DEV is the only protection against overfitting.

## 8. Cost and order of work
Local only: no download, no GPU, no rental. Cisco answers about 3 × 1,000 (DEV) + 1,900 (gate) + about 5,600 (stream
messages, chosen prompt only) at roughly 0.25 to 0.5 s each: well under 2 hours; the 80 loop runs under an hour. Run
alone (no MLX training or Ollama 7B at the same time). The Mac has about 3 GB of disk free: free space first.

1. Approve this draft. 2. Append to `PLAN.md`, commit. 3. Write `cisco_prompt_l15.py` (and tests) reusing the L14 modules; commit.
4. Run stage 0 and the gate once. 5. Only if the gate passes, run stage 2 once. 6. Record the result, pass or fail,
and update the paper (V-F) either way.

## 9. Open choices (defaults chosen; say if you want otherwise)
- Add Qwen2.5-7B (general model, M2 rates r 0.89, f 0.054) as an extra checker, to ask whether "security-specialised"
  matters? Default: no, to keep this block small.
- Keep S2 strict (default) or register "fewer harmful updates than N" instead (a weaker rule).
