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
