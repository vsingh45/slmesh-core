# DRAFT: Block L16, is Cisco a worthwhile specialist node on cyber-threat-intelligence tasks? (third version)

**Status: DRAFT of 2026-12-01, version 3, written to the author's six conditions. Not registered, no model has been run. Binding only
when approved and appended to `PLAN.md`. Helper code (parsers, CVSS formula, power calculation) is written and tested first:
`research/ctibench_l16.py`, `tests/test_ctibench_l16.py`.**

## 0. Why, and disclosure
L14 and L15 used Cisco's Foundation-sec 1.1 8B on a task it is not built for (bank customer messages) and found no gain. A topic
router can send security messages to Cisco (accuracy 0.91 on a fresh synthetic set, `examples/security-routing/`), but Cisco's
free-text answers on those messages were not shown better than Qwen2.5-7B's (17 against 23, p 0.43, one AI judge, synthetic messages).
This block tests Cisco **where its own report claims an edge** (CTIBench: above its parent Llama-3.1-8B by more than 3 points on
question answering, above GPT-4o-mini by 6.1 on CVE-to-weakness mapping; from search summaries, not read in full). The tasks, prompts,
metrics and thresholds are fixed here, before any answer exists; no prompt tuning. **The result is final: if Cisco shows no edge here,
the Cisco line stops and that is reported.** Scope: vulnerability and threat-intelligence knowledge, not finding bugs in source code.
Licence: CTIBench is CC BY-NC-SA 4.0 (dataset card and repository): fine for this research, not redistributed here (files stay in
`~/slmesh-work`, only ids, scripts and results are committed), cited.

## 1. Two separate results
- **(a) Model against model.** V1 (main): Cisco against **Llama-3.1-8B-Instruct**, the model it was built from, so any gain comes from
  the security training. V2 (second): Cisco against **Qwen2.5-7B-Instruct**, the strongest general local model.
- **(b) The whole mesh.** Does the router send CVE-style and exam-style security inputs to Cisco, keep other inputs away, and what is
  the end-to-end accuracy against always-Qwen and always-Cisco?

## 2. Data
| Set | Source | Items | Used for |
|---|---|---|---|
| CTI-MCQ | CTIBench, whole file | 2,500 | accuracy (judged) |
| CTI-RCM + CTI-RCM-2021 | CTIBench, both whole files, pooled | 1,000 + 1,000 | CWE accuracy (judged) |
| CTI-VSP | CTIBench, whole file | 1,000 | CVSS score error (reported, not judged) |
| **Fresh CVEs** | NVD API: published 2026-01-01 to 2026-11-30, after Cisco 1.1's release on 2025-11-20 and after the training cut-offs of all three models; drawn uniformly over weeks, seed 0 | 500 | contamination check (RCM and VSP) |
| LoRA training CVEs | NVD, published 2022 to 2024, seed 0, **minus every CVE id in CTIBench or the fresh set** | 3,000 | optional arm (section 6) |
Fresh and training CVEs keep only: one distinct specific CWE in the NVD record (the Primary entry; `NVD-CWE-Other` and `noinfo` are dropped), an
English description, and a CVSS v3.1 vector. Labels are NVD's own and are noisy (many come from the issuing vendor); counts after
filtering are reported. Their prompts are CTIBench's RCM and VSP prompts with the description replaced.

## 3. Prompts, answers, metrics (fixed)
- Prompts: the dataset's own `Prompt` column, verbatim. Temperature 0. Chat template of each model. Maximum new tokens: 16 (MCQ), 512 (RCM),
  640 (VSP; the prompts ask for a short justification first). Cisco: llama-server, GGUF Q4_K_M, as in L14. Llama and Qwen: Ollama
  (`llama3.1:8b`, `qwen2.5:7b-instruct`, Q4_K_M, digests recorded). All local, one model at a time, answers cached.
- Parsing and scoring as in `ctibench_l16.py`: first standalone A to D; last `CWE-n`; last complete valid CVSS v3 vector. Unparsable
  answers count as wrong (MCQ, RCM) or as a score error of 10 (VSP); their share is reported. VSP: mean absolute difference of the base
  score (CTIBench's metric, computed from the vectors with the tested CVSS 3.1 formula) and the share of the 8 fields matched.

## 4. Analysis and criteria
Paired bootstrap (10,000 resamples, seed 0), 95% percentile intervals, on items answered by both models.
- **A task passes** when the interval for (Cisco minus other model) is above 0 **and** the measured gain is at least +0.02.
- **V1** passes when MCQ **and** pooled RCM pass against Llama-3.1-8B. **V2** passes when they pass against Qwen2.5-7B.
- **C (contamination):** on the fresh CVEs, Cisco minus Llama (RCM accuracy) is positive and at least half its gain on CTI-RCM; its interval is
  reported (500 items cannot make it significant). If V1 passes but C fails, the edge may be training overlap and is not accepted.
**Power** (chance that a true +0.03 gain passes; discordant share = items where exactly one model is right; from `power_table()`):
| items | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|
| 1,000 | 0.84 | 0.57 | 0.41 | 0.32 |
| 2,000 (pooled RCM) | 0.92 | 0.84 | 0.69 | 0.57 |
| 2,500 (MCQ) | 0.94 | 0.87 | 0.78 | 0.66 |
So MCQ is adequately powered unless the models disagree on nearly half of the items, RCM is borderline at 0.3, and the fresh set (500) is
not powered for significance. After the run the real discordant share is computed: a failed task is called **inconclusive** (power below 0.8
at the observed share) or **no edge of 3 points** (otherwise). Either way the verdict is "not shown".

## 5. Stage 2: the mesh (b), run only if V1 passes
1. Add answer modes (`mcq`, `cwe`, `cvss`) to the security node, with tests; check on 50 items per task that the mesh's answers equal the cached
   stage-1 answers (same prompt, temperature 0).
2. Retrain the topic router on: CVE descriptions from the LoRA training CVEs and CyberMetric-2000 exam questions (already downloaded) as
   "security"; as "other", a non-security multiple-choice set of the same format (for example non-security subjects of a public exam
   benchmark; **not yet chosen**, licence and size to check), Dolly, Banking77, ham SMS and the 400 synthetic task messages. Held out
   and never trained on: all CTIBench and fresh items, the 44 and 58 hand- or AI-written messages.
3. **R1:** at least 0.95 of the CTIBench items reach Cisco. **R2:** at most 0.02 of held-out non-security items reach Cisco. One run, threshold 0.5.
4. **E (reported, not judged):** on a mixed stream (all test items plus as many non-security items), accuracy of the routed mesh (security
   to Cisco, rest to Qwen2.5-7B) against always-Qwen2.5-7B and always-Cisco, computed from the cached answers.

## 6. Optional arm, stage 3: a tuned small node against the vendor specialist
Qwen3-0.6B LoRA (the L5 settings, seed 0, one run) trained on the 3,000 LoRA CVEs to output the CWE id, then scored on pooled CTI-RCM and the fresh
CVEs. **Reported, not part of the verdict**: does a tuned 0.6B node match Cisco and the two 7B-8B models on CWE mapping, at about a fiftieth of the
size? Its output format is short (a CWE id), unlike the CTIBench prompt, which is stated beside the result. Not run while another model is.

## 7. Verdict
"Cisco is a worthwhile specialist node" only if **V1, V2, C, R1 and R2 all hold**. Otherwise: not shown, which condition failed, and whether
inconclusive. No other prompts, models, samples or thresholds are tried after seeing results; one run per stage; a crash resumes from its cache.

## 8. What could make it fail
- The reported edge is about 3 points and may not exist for the 1.1 Instruct model against Llama-3.1-8B-Instruct.
- Qwen2.5-7B is newer than Cisco's parent and may simply be better (V2).
- Prompt-format and chat-template differences between runtimes; answers cut at the token limit.
- Overlap with training data (C addresses it only partly; 500 fresh items are few and NVD labels are noisy).
- The router may pass R1 on style alone; the format-matched negatives are there to expose that.

## 9. Cost and time
Local only: no rental, no model download; data is megabytes (CTIBench about 6 MB, NVD a few tens of MB). Estimated answer time from earlier
runs (about 10 s per long answer): Cisco about 12 hours (MCQ, both RCM files, VSP, fresh RCM and VSP); Llama-3.1-8B about 12 hours;
Qwen2.5-7B about 7 hours (MCQ, both RCM files and fresh RCM only; VSP is not judged); LoRA arm under 1 hour. **About 30 to 35 hours of machine
time, over several nights, resumable.** The Mac has about 2.6 GB of disk free: cached answers are small, but free space first.

## 10. Choices for you (defaults chosen)
1. Run Qwen2.5-7B on all sets (default: MCQ, RCM and fresh RCM only, about 5 hours less).
2. Which non-security multiple-choice set to use for the router (default: I pick one and check its licence before registering).
3. Include the optional LoRA arm (default: yes).
4. The 2026 window for fresh CVEs (default: 2026-01-01 to 2026-11-30).
