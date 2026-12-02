# DRAFT: Block L16, Cisco as a cybersecurity specialist node (route only real cybersecurity tasks to it)

**Status: DRAFT of 2026-12-01. Not registered, nothing run, no data downloaded. Binding only when approved and appended to `PLAN.md`.**

## 0. Why, and disclosure
L14 and L15 used Cisco's Foundation-sec 1.1 8B on a task it is not built for: bank customer messages, where our "security" group
means "I lost my card" or "a random charge got added". It caught 55 to 59% of those. This block asks the question the other way
round: **give Cisco only genuine cybersecurity tasks, keep everything else away from it, and see whether it earns its place.**
Motivated by L14 and L15 (both negative) and by the author's idea (2026-12-01). It is a new question, not a rescue of the
label check. Cisco's own report says its edge over its parent model is on threat-intelligence tasks (CTIBench), with no gain on
CyberMetric (checked by search summary only), so the data below leans on threat-intelligence tasks. A negative result is likely
to be informative either way.

## 1. Two questions
- **Q1, routing:** can a cheap router send genuine cybersecurity tasks to Cisco and keep other tasks, including the bank messages
  about lost cards and unrecognised payments, away from it?
- **Q2, value:** on genuine cybersecurity tasks, is Cisco better than a general model of the same size, enough to pay for a
  second 8B node in the mesh?

## 2. Task pool (to be verified before registration)
| Pool | Source | Use |
|---|---|---|
| Cyber, threat-intelligence questions | CTIBench multiple-choice (public; size, format and licence **not yet checked**) | Q1 positives, Q2 scoring |
| Cyber, phishing messages | our SMS phishing messages (`smishing_*`; real, but already scored in earlier blocks, so not fresh) | Q1 positives, Q2 scoring (known: Cisco recall 0.985, false alarms 0.17 in an earlier test) |
| Not cyber | Banking77 test messages, all 77 intents, **including the 6 intents we called "security"** | Q1 negatives; those 6 are the hard negatives |
| Not cyber, same format as the questions | a general multiple-choice set (for example non-security subjects of a public exam benchmark; **not yet chosen**) | Q1 negatives that look like the cyber questions, so the router cannot just detect "multiple-choice format" |

Downloads are small (megabytes); nothing near the 2 GB limit. If CTIBench cannot be obtained, fall back to CyberMetric-500 and
say that this is where Cisco is not expected to gain.

## 3. Q1: the router
A TF-IDF logistic router (cyber / not cyber), trained on one half of each pool and scored on the other half, split by message.
Also reported: a plain keyword-list baseline. **Criteria (all):**
- R1: at least 0.98 of held-out cyber tasks go to Cisco.
- R2: at most 0.01 of held-out non-cyber tasks go to Cisco.
- R3: at most 0.02 of the 6 hard-negative Banking77 intents go to Cisco.
Known weakness, stated in advance: a router can be learning which dataset a text came from, not what it is about. The same-format
negatives are there to expose that; if R2 fails only on them, that is the finding.

## 4. Q2: is Cisco better on the cyber tasks?
Same messages, same prompt format, temperature 0, answers cached, first-letter or first-word parsing fixed before the run:
Cisco Foundation-sec 1.1 8B (local, as in L14); **Qwen2.5-7B-Instruct** (local through Ollama, already used in M1); and the small
Qwen3-0.6B (cached) as a cheap reference. Never run two models at once on this Mac.
**Criterion V1:** on the threat-intelligence questions, Cisco's accuracy minus Qwen2.5-7B's is at least +0.03, with a 95% paired
bootstrap interval above 0. Phishing messages are reported (macro-F1, false alarms), not judged, since a trained small model
already does that task.
**Mesh reading (reported, not a criterion):** on a mixed stream, routed (cyber to Cisco, rest to Qwen2.5-7B) against always
Qwen2.5-7B, at the model-card costs used in M1 (both 8 units).

## 5. Verdict rule
"Specialist node worth having" only if R1, R2, R3 and V1 all hold. Otherwise: **not shown**. No other prompts, thresholds or models
are tried after seeing results. One run per stage.

## 6. What could make it fail
- Cisco is no better than Qwen2.5-7B on these questions (plausible: its report shows no gain on CyberMetric).
- The router passes only because the datasets look different.
- CTIBench terms of use or format block a clean test.
- The fair like-for-like comparison is Cisco against its parent, Llama-3.1-8B-Instruct. That is a download of about 5 GB, so it needs
  your approval and is **not** in this plan unless you ask.

## 7. Cost
Local only, no rental. Roughly 1 to 2 hours of model answers for about 2,000 short tasks across three models; small downloads
only. The Mac has about 3 GB of disk free.

## 8. Choices for you (defaults chosen)
1. Add the Llama-3.1-8B-Instruct comparison (about 5 GB download)? Default: no.
2. Dataset for the same-format negatives: default a public general-knowledge multiple-choice set; I will confirm size and licence first.
3. Include phishing messages as cyber tasks? Default: yes.
