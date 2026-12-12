# slmesh adapt: demonstration (2026-12-12)

`make_demo_data.py` builds 400 security and 400 finance rows; `demo-mesh.yaml` names the models (8-bit copies from research/quant).
Run: `slmesh adapt demo-mesh.yaml security run --data security.csv` (and `general` with finance.csv). One run each, nothing accepted.

| Model (8-bit) | Data | Trained / held out | Same as reference: untuned -> tuned | F1 | Peak memory |
|---|---|---|---|---|---|
| Foundation-Sec 8B | CVE -> CWE id | 294 / 74 | 43.2% -> 55.4% | 0.656 -> 0.777 | 14.9 GB |
| Qwen2.5-7B | Banking77 message -> intent | 294 / 73 | 0.0% -> 54.8% | 0.000 -> 0.575 | 10.3 GB |

Caveats: Qwen's prompt did not list the 77 labels, so untuned 0% is mostly "does not know the label names"; Foundation-Sec's untuned answers
often add the weakness name after the id, which exact match counts as wrong. Small held-out sets, one run.

## Re-score by id (rule written before the run, 2026-12-12)

The first Cisco result (43.2% to 55.4% exact) counted "CWE-125: Out-of-bounds Read" as wrong. This re-scores the same adapter (security v1), same 74 held-out questions, temperature 0, one run, no retraining (`rescore.py`). **Correct = the first `CWE-<number>` in the reply equals the reference id.** Reported: id-correct before and after, replies with extra text, right-to-wrong and wrong-to-right counts. Whatever it shows is reported; no second run.

**Result (real, one run, 74 held out):**

| | Untuned | Tuned |
|---|---|---|
| Right id | 50 (67.6%) | 41 (55.4%) |
| Replies with extra text | 34 | 1 |
| Right to wrong / wrong to right | 18 / 9 | |

By id, tuning made Cisco **worse** (-9 questions). The exact-match gain (43.2% to 55.4%) came only from dropping the weakness name after the id. The tuned model also lost 18 ids the untuned one had and gained 9. Likely causes (not tested): 221 steps on about 300 examples nudges the answers toward the common ids, and the demo labels are noisy. Answers are in `results/cisco-rescore.json`. Lesson for the tool: exact match rewards format, so `compare.md` should also say how many replies changed, and a task with a known id format should be scored by id. `answers.json` is now saved in every version so this can be done without a re-run.
