# DRAFT: Block L16, is Cisco a worthwhile specialist node on cyber-threat-intelligence tasks?

**Status: DRAFT of 2026-12-01 (second version; replaces the first). Not registered, nothing run, no data downloaded. Binding only
when approved and appended to `PLAN.md`.**

## 0. Why, and disclosure
L14 and L15 used Cisco's Foundation-sec 1.1 8B on a task it is not built for (bank customer messages) and found no gain. A
routing smoke test with hand-written messages (`examples/security-routing/`) then showed that a topic router can send security
messages to Cisco (accuracy 0.91 on a fresh synthetic set), but Cisco's free-text answers on those messages were **not shown
better** than Qwen2.5-7B's (17 against 23 judged comparisons, p 0.43, synthetic messages, one AI judge).
Cisco's own report claims an edge on CTIBench: above its parent Llama-3.1-8B by more than 3 points on question answering and
above GPT-4o-mini by 6.1 on mapping CVE text to weakness types (known from search summaries only). This block tests that claim
where it should hold, with exact-match scoring and no AI judge. Motivated by the earlier negative results and the author's
questions; the thresholds below are judgment calls. Cisco may have seen CTIBench-like text in training; that cannot be ruled out.

## 1. Questions
- **V1, specialisation:** is Cisco better than the model it was built from (Llama-3.1-8B-Instruct)?
- **V2, worth a node:** is Cisco better than the best general local 7B (Qwen2.5-7B-Instruct)?
- **R, routing:** can the mesh's topic router send these tasks to Cisco and keep other tasks away from it?

## 2. Tasks and data (CTIBench; **licence, exact sizes and file format not yet checked**)
Public benchmark, Hugging Face `AI4Sec/cti-bench` (five TSV files). Sources disagree slightly on sizes (about 2,500 / 1,000 / 1,000).
If the licence does not allow this use, stop.
| Task | Input | Correct answer | Scoring | Sample (seed 0) |
|---|---|---|---|---|
| CTI-MCQ | a threat-intelligence multiple-choice question | one letter | accuracy | 500 |
| CTI-RCM | a CVE description | its CWE weakness ID | exact ID match | 300 |
| CTI-VSP | a CVE description | a CVSS v3 vector | mean exact match over the 8 vector fields | 300 |
The rest of each file (unsampled rows) is kept apart for router training (section 4). CTI-ATE/TAA are not used (names differ by source;
the Cisco report focuses on MCQA, RCM and VSP).

## 3. Stage 1: model comparison (V1, V2)
Three models, same prompt per task, temperature 0, at most 64 new tokens (RCM, MCQ) or 128 (VSP), answers cached, parsing fixed
before the run (first letter; first "CWE-n"; vector fields by regex; unparsable counts as wrong, share reported):
Cisco Foundation-sec 1.1 8B Instruct (Q4_K_M, llama-server, as in L14); Llama-3.1-8B-Instruct (Ollama `llama3.1:8b`, already installed,
no download); Qwen2.5-7B-Instruct (Ollama, already installed). One model at a time.
**Criteria:** per task, the paired bootstrap 95% interval of (Cisco minus other model) accuracy.
- **V1:** Cisco minus Llama-3.1-8B is at least +0.03 and the interval is above 0 on **both MCQ and RCM**.
- **V2:** the same against Qwen2.5-7B on both MCQ and RCM.
VSP is reported, not judged (its score is noisier and a field-wise match is a rough measure).

## 4. Stage 2: routing and the mesh (only if V1 holds; otherwise a node for these tasks is not worth building)
- Add answer modes to the security node so the mesh can ask it for a letter, a CWE ID or a CVSS vector (today it returns only a
  scam/benign verdict). Tests first.
- Retrain the topic router with the unsampled CTIBench rows as "security" examples and, as format-matched "other" examples, a
  non-security multiple-choice set (for example non-security subjects of a public exam benchmark; **not yet chosen**, size and licence to
  check) so the router cannot just detect "multiple-choice format". The sampled CTIBench rows, the 44 hand-written messages and the 58
  fresh synthetic messages stay out of training.
- **R1:** at least 0.95 of the sampled CTIBench tasks reach Cisco. **R2:** at most 0.02 of the non-security items (format-matched
  multiple-choice, the 44's and the 58's "other" messages) reach Cisco. One run, threshold 0.5.
- Mesh reading (reported, not judged): on a mixed stream, routed (security to Cisco, rest to Qwen2.5-7B) against always-Qwen2.5-7B.

## 5. Verdict rule
"Cisco is a worthwhile specialist node" only if V1, V2, R1 and R2 all hold. Otherwise **not shown**, and which one failed is stated.
No other prompts, models, samples or thresholds after seeing results. One run per stage; a crash resumes from its cache.

## 6. What could make it fail
- Cisco's edge is about 3 points; with 500 and 300 items intervals are about ±4 points, so a real small gain may not show.
- V2 may fail even if V1 holds: Qwen2.5-7B is a newer general model than Cisco's parent.
- Training overlap with CTIBench could flatter Cisco, so a pass is an upper bound.
- The router may pass R1 only because of the benchmark's style.
- This tests vulnerability and threat-intelligence knowledge, **not finding bugs in source code**; that needs its own data and plan.

## 7. Cost
Local only, no rental, no model download; CTIBench and the extra multiple-choice set are megabytes. About 1,100 prompts for each of three
models, mostly short answers: roughly 1 to 2 hours. The Mac has about 2.6 GB of disk free. Never two models at once.

## 8. Choices for you (defaults chosen)
1. Sample sizes 500 / 300 / 300 (default) or the full files (longer, tighter intervals).
2. Which non-security multiple-choice set for the router's format-matched negatives (default: I pick one and check its licence first).
3. A separate code-vulnerability test (default: not in this block).
