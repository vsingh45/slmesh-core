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
