# Security routing smoke test

`routing_test_questions.jsonl`: 44 hand-written messages (22 `security`, 22 `other`, half of the `other` are look-alikes).
**Synthetic, written by hand: a demo of the tool, not evidence for a paper.**

```bash
python scripts/route_check.py examples/security-routing/mesh.yaml examples/security-routing/routing_test_questions.jsonl out.json
```

Result of the one run on 2026-12-01 (`route_check_result.json`; mesh as in `mesh.yaml`, cascade thresholds 0.85 / 0.75, nothing tuned):

| | sent to the Cisco node | not sent |
|---|---|---|
| 22 `security` messages | 10 | 12 |
| 22 `other` messages | **20** | 2 |

The cascade is not a topic router. It asks the small classifier (untrained Qwen3-0.6B) first and goes on to Cisco only when
that model is **unsure** (confidence below 0.85). The small model was confident on 12 security messages (for example the
phishing and smishing lines, called "scam" at 1.0), so Cisco never saw them, and it was unsure on 20 of the 22 other messages,
so those went to Cisco. To send only cybersecurity messages to Cisco, the mesh needs a router that decides by topic (plan: block L16).
Two lines (`s21`, `s22`) are Banking77-style card cases listed as `security` here, although the author has also said card
and lost-phone messages should not go to Cisco: decide which before using them as a target.

## Second run: a topic router (2026-12-01)

`mesh.topic.yaml` uses `planner: { type: topic, ... }` (`slmesh/planner/topic.py`): a TF-IDF model decides by topic before any
model is called; security-topic messages go to the Cisco node only, the rest to the small classifier only. The model
(`topic_router/`, trained by `scripts/train_topic_router.py`) learned from public data only: CyberMetric questions and SMS
phishing as "security"; Banking77 (all 77 intents, so lost-card and unrecognised-payment messages count as "other"), Dolly
instructions without a security word, and ham SMS as "other". The 44 test messages were excluded from training and never used to
choose anything. Held-out check on the training sources: security recall 0.96, false alarms 0.042.

On your 44 messages (one run, threshold 0.5 fixed in advance; `route_check_result_topic.json`):

| | sent to the Cisco node | not sent |
|---|---|---|
| 22 `security` messages | 8 | 14 |
| 22 `other` messages | 3 | 19 |

Route accuracy 0.61 (0.66 if `s21` and `s22` are counted as `other`). Better than the cascade (0.27) but poor. It missed
nearly every first-person incident message, including the plain phishing email (`s01`, p 0.05) and the USPS text (`s02`, 0.04):
its "security" examples are exam-style questions and old British prize-draw spam, so they look nothing like these. It sent
a book request, a translation request and an order notice to Cisco by mistake. A router needs training examples that
look like the messages it will see; none of the public sets used here do.

## Third run: the router with examples written for this task (2026-12-01)

`mesh.topic2.yaml` / `topic_router_v2/`: the same router, retrained with 400 messages written for this task
(`synthetic_train_400.jsonl`: 200 security incident-style messages over 20 kinds, 200 other, half of them look-alikes). They
were written by a separate AI writer that was told only the topic list and could not see your 44 messages or the test set;
80% were trained on (repeated 5 times, a weight fixed before the run), 20% held out (accuracy there 0.80). Threshold 0.5.
Lost-card, unrecognised-charge and lost-phone messages were left out of both classes (the Banking77 messages in the
public data count them as "other").

**Fresh test:** a second blind writer produced 60 messages (30 and 30). Two "other" messages were dropped because they were
near-copies of training messages (4-gram overlap 0.64 and 0.69), leaving 58 (`synthetic_fresh_test_58.jsonl`). One run through
the mesh (`route_check_result_topic_v2_fresh58.json`): **25 of 30 security messages reached Cisco, 0 of 28 others did,
route accuracy 0.91.** Missed: a Wi-Fi evil twin, MFA fatigue, a browser extension, a fake tech-support popup, strange sign-ins.

**Your 44, scored again** (never trained on; but this is their second look, after the first result was known):
15 of 22 security messages reached Cisco, 1 of 22 others (the book request); accuracy **0.82** (0.61 before). Missed: `s02` smishing,
`s06` ransomware, `s08` MFA fatigue, `s10` session hijack, `s14` account takeover, and the two card/phone cases `s21`, `s22`.
Counting `s21` and `s22` as "other": 15 of 20 and 1 of 24, accuracy 0.86.

Read these numbers with care: both test sets and the training messages come from AI writers of the same family, so they share
a style, and the fresh set is easier than real traffic. The held-out false-alarm rate on the public "other" data rose from
4.2% to 7.3% when the examples were added. A real check needs messages from real users.

## Do the routed messages get better answers from Cisco? (2026-12-01; `answer_compare/`)

The 40 security messages the topic router sent to Cisco correctly (25 fresh + 15 of the original 44) were answered by the
Cisco model and by Qwen2.5-7B-Instruct (same prompt, temperature 0, 400-token cap, `scripts/answer_compare.py`), then compared
by a separate AI judge that saw only the message and two unlabelled answers in shuffled order. Rule written before the run:
Cisco counts as better only with at least 60% of the decided comparisons and a sign-test p below 0.05.

**Result: Cisco won 17, the general model 23, no ties (42.5%, p 0.43): not shown better.** Cisco ignored the 150-word limit
in 39 of 40 answers (mean 204 words against 111; the general model went over once). The winner was the longer answer in 17 of 40.

Limits: synthetic messages; one AI judge; its notes are boilerplate ("judged on correctness, usefulness, brevity and clarity"),
so the reasons cannot be checked, and it split exactly 20 / 20 between positions A and B despite being told not to balance them.
Treat the result as "no clear difference", not as Cisco being worse. The mesh's own `security` node returns only a verdict
(scam or benign) today; free-text answers like these would need an answer mode added to the node.
