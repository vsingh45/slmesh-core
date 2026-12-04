# L16: details for updating the paper

Source of every number: `research/results/block_l16_models.json` (stage 1, commit f5e13bb); plan, deviation and addition in
`research/PLAN.md`, block L16. Stage 2 numbers: `research/results/block_l16_mesh_check.json` and `block_l16_mesh.json`.

**Added to DRAFT.md on 2026-12-04** (Section V-G and related places); the draft now supersedes the wording below.

## Suggested placement in DRAFT.md
- V. Results: new subsection "RQ6: Is a security specialist model a worthwhile mesh node? (registered, L16)".
- IV.A / IV.B: add the data and models below. VII: add the threats. Appendix: add the verdict row. Abstract and VIII: one sentence.

## Question
Is Cisco's Foundation-sec 1.1 8B Instruct a worthwhile specialist node on cyber-threat-intelligence tasks, compared with the model it
was built from (Llama-3.1-8B-Instruct) and with a strong general local model (Qwen2.5-7B-Instruct)?

## Data
| set | items | role |
|---|---|---|
| CTIBench CTI-MCQ | 2,500 | judged |
| CTIBench CTI-RCM and CTI-RCM-2021 (CVE description to CWE) | 1,000 + 1,000 | judged, pooled |
| CTIBench CTI-VSP (CVSS vector) | 1,000 | reported only |
| Fresh CVEs from NVD, published 2026-01-01 to 2026-11-30, drawn over weeks (seed 0) from 5,918 candidates | 500 | training-overlap check |
| MMLU, all subjects but computer security, held out | 500 | non-security look-alikes, reported |

All three models: Q4_K_M quantisation, temperature 0, one Apple M1 Pro (32 GB). Cisco through llama.cpp's llama-server (chat template
from the GGUF), the other two through Ollama. Prompts are the datasets' own, unchanged. Limits: 16 new tokens (MCQ, MMLU), 512 (CWE),
640 (CVSS). Unparsed answers count as wrong (CVSS: score error 10).

## Registered criteria
A task passes when the paired bootstrap 95% interval (10,000 resamples, seed 0) of Cisco minus the other model is above 0 and the gain is
at least 0.02. V1: MCQ and pooled CWE pass against Llama. V2: the same against Qwen. C: fresh-CVE gain over Llama is positive and at
least half the CTI-RCM gain. R1: at least 0.95 of CTIBench items routed to Cisco. R2: at most 0.02 of held-out non-security items routed
to Cisco. "Worthwhile" only if V1, V2, C, R1 and R2 all hold.

## Results (stage 1)
| accuracy | Foundation-sec 1.1 8B | Llama-3.1-8B | Qwen2.5-7B |
|---|---|---|---|
| CTI-MCQ | 0.636 | 0.475 | 0.626 |
| CTI-MCQ, cut-off replies replaced | 0.637 | 0.492 | 0.626 |
| CTI-RCM | 0.704 | 0.573 | 0.596 |
| CTI-RCM-2021 | 0.656 | 0.518 | 0.573 |
| Fresh 2026 CVEs, CWE | 0.506 | 0.358 | 0.392 |
| MMLU held out | 0.524 | 0.396 | 0.650 |

| Cisco minus other | gain | 95% interval | label |
|---|---|---|---|
| Llama, MCQ | +0.161 | [+0.140, +0.182] | pass |
| Llama, MCQ cut-off check | +0.146 | [+0.124, +0.167] | pass |
| Llama, pooled CWE | +0.135 | [+0.116, +0.153] | pass |
| Qwen, MCQ | +0.010 | [-0.009, +0.029] | no edge of 3 points |
| Qwen, MCQ cut-off check | +0.011 | [-0.008, +0.030] | no edge of 3 points |
| Qwen, pooled CWE | +0.096 | [+0.075, +0.116] | pass |

C: +0.148 [+0.108, +0.188] on fresh CVEs against +0.131 on CTI-RCM: met.

CVSS (mean absolute base-score error, Cisco / Llama): CTIBench 1.88 / 1.86, difference interval [-0.14, +0.18]; fresh 2.49 / 1.78,
[+0.45, +0.97]. Field match 0.72 / 0.71 and 0.66 / 0.70. Cisco gave no parsable vector for 6.0% and 11.4% (Llama 0.4% and 0%).

**Verdict: V1 holds, V2 fails, C holds: not shown.**

## Stage 2 (routing; run once, after the stage-1 result, so it could not change the verdict)
Router: TF-IDF + logistic regression over the request text, threshold 0.5, trained on CVE descriptions, CyberMetric questions and
synthetic security messages against MMLU, Banking77, Dolly, ham SMS and synthetic other messages (9,479 entries).

| measure | result | bar |
|---|---|---|
| answers through the mesh equal to cached answers | 150 / 150 | |
| R1: CTIBench items routed to Cisco | 0.997 (n = 5,500) | at least 0.95: met |
| R2: held-out non-security items routed to Cisco | 0.065 (n = 1,253) | at most 0.02: not met |
| R2 by source | MMLU 0.148, ham 0.027, synthetic 0.024, Dolly 0.014, Banking77 0.000 | |

| E (reported only) | security items (5,000) | MMLU held out (500) | equal weight |
|---|---|---|---|
| routed mesh | 0.641 | 0.634 | 0.637 |
| always Qwen2.5-7B | 0.586 | 0.650 | 0.618 |
| always Cisco | 0.641 | 0.524 | 0.582 |

E has no interval; the two groups are weighted equally by construction, and a different traffic mix would give a different result.

## Draft text (plain; edit to taste)
> We registered a test of a security-specialised model, Foundation-sec 1.1 8B Instruct, as a node of the mesh on CTIBench. Against
> its parent, Llama-3.1-8B-Instruct, it was more accurate on multiple-choice questions (+0.161) and on mapping CVE descriptions to CWE
> classes (+0.135), and the latter advantage held on 500 CVEs published after its release (+0.148). Against Qwen2.5-7B-Instruct it was
> ahead on CWE mapping (+0.096) but not on multiple-choice questions (+0.010, 95% interval -0.009 to +0.029). The registered criterion
> required both, so the model was not shown to be a worthwhile specialist node. It did not improve on its parent at CVSS severity
> prediction. A TF-IDF topic router then sent 99.7% of the CTIBench items to the specialist but also 6.5% of held-out non-security
> items (registered cap 2%), mostly general multiple-choice questions (14.8%). On an equally weighted mix, the routed mesh scored
> 0.637, against 0.618 for always using the general model (reported, not a registered criterion).

## Threats to validity (add to VII)
- The advantage over the parent is not shown to be specific to security: Cisco was also 0.128 ahead on non-security MMLU. Llama gave no
  parsable letter for 29% of those (16-token limit; Cisco 11%), so that figure is hard to interpret.
- The 16-token MCQ limit cut replies unevenly. A check added after counting unparsed replies, before any scoring, re-asked all cut-off
  items with 512 tokens; MCQ had to pass both ways.
- Different runtimes (llama.cpp and Ollama) and chat templates; quantised weights only.
- Deviation: Cisco's host prompt cache was switched off partway (memory); only part of the reported-only CVSS set was affected.
- The Mac lost power during the Llama and Qwen runs; runs resumed from cached answers, bitwise identity not checked.
- CTIBench may overlap training data; the fresh set has 500 items and NVD labels are noisy.
- One run per model; the interval reflects item sampling only.
- Routing: negatives and positives come from different public sources, so the router may separate sources more than topics.
- Scope: vulnerability and threat-intelligence knowledge, not finding bugs in source code.

## References
- Foundation-sec technical report: `weerawardhena2025foundationsec`, already in `references.bib`.
- [VERIFY before adding] CTIBench: Alam, Bhusal, Nguyen, Rastogi, "CTIBench: A Benchmark for Evaluating LLMs in Cyber Threat
  Intelligence", NeurIPS 2024 (Datasets and Benchmarks). Dataset licence CC BY-NC-SA 4.0.
- [CITATION NEEDED] Llama-3.1, Qwen2.5, MMLU, CyberMetric, Dolly, NVD.
- The Foundation-sec report's own claimed margins were read only from search summaries: check the report before quoting any.
