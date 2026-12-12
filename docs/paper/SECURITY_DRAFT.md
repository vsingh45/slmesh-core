# DRAFT: a small-model security check for AI agents

Working draft, 2026-12-12. Every number below comes from a result file in the repo (named in brackets). `[CITATION NEEDED]` and
`[DATA REQUIRED]` mark things I could not fill without inventing them. Labels: REAL = measured on real data; SYNTHETIC = built by us.

## Title options

1. A Small-Model Security Check for AI Agents: A Prompt-Injection Detector, a Domain Model, and What Their Tests Do and Do Not Show
2. Guarding AI Agents with Small Models: A Held-Out Evaluation of a Prompt-Injection Detector and Quantised Security Models

(The old title, "Learning to Route a Heterogeneous Small-Model Mesh from Implicit User Feedback", is not supported by the evidence; see the brief.)

## Abstract

AI agents read text they did not write: emails, web pages, tickets, tool output. An attacker can hide instructions in that text. We
describe a security check built from small models that runs next to an agent, decides nothing itself, and returns a probability that a
text contains an injected instruction, for a separate gateway to act on. The check has three parts: a fine-tuned DeBERTa-v3-small
detector (LoRA) used as a first pass; a security-specialised 8B model (Foundation-Sec 1.1) for questions the detector escalates; and a
topic router. We evaluate the detector on four public sets it never trained on, with a check for near-duplicate leakage between training
and test data. The final detector catches 84% of deepset attacks without close copies in training (120/143) and 67% of attacks in many
languages (692/1034), with 24% false alarms on harmless text that contains attack-like words (81/339) and none on 250 XSTest prompts; keyword
rules caught 2 of 263 and 0 of 1,034. We also report where it fails: attacks in the middle or end of long documents are mostly missed
within a 180 ms deadline, and the model was never tested on real tool output. For the security model we compare 4-bit and 8-bit copies on
2,000 vulnerability-classification questions: 8-bit is right on 57.8% against 52.2%. Most results are one pre-registered run.

## 1. Introduction

Contributions, each mapped to the section that supports it:

1. A guard architecture that separates *detecting* (core: small models returning probabilities) from *deciding* (a gateway that allows,
   redacts, holds or blocks). Section 3.
2. A prompt-injection detector with a held-out, leak-checked evaluation, including a documented leak we found in our own data. Section 4.
3. A pre-registered selection of the final detector, and an honest account of its failures (long text, non-English, false alarms). Section 4.
4. A 4-bit versus 8-bit comparison of the security model and a general model on security, finance and software-asset questions. Section 5.
5. A way for a team to adapt a model to its own examples with held-out scoring, human approval and rollback, demonstrated on both models. Section 6.

Not claimed: that the detector is production-ready; that it generalises to real tool output; novelty over existing injection detectors
`[CITATION NEEDED: prior detectors, e.g. other fine-tuned classifiers, and benchmarks]`; that small models match large ones in general.

## 2. Related work

`[CITATION NEEDED]` for each: prompt injection in LLM agents; indirect injection through tool output; fine-tuned and rule-based injection
detectors; over-defence benchmarks (the NotInject and XSTest sets are used here as such); LoRA and QLoRA; quantisation of 7-8B models;
security-specialised LLMs (Foundation-Sec); cascades and routing with small models. Write this section after the references are verified.

## 3. System

**Core decides how likely a text is to be an attack; the caller decides what to do about it.** Core never takes an action. Sources: `slmesh/guardcheck/`, `Dockerfile` and `research/guard/` of SLMesh core (branch guard-engine), and the v1 request/response contract it implements.

### 3.1 The caller

Core is called by a separate gateway product (SLMesh Guard) that masks private data before text reaches core, turns core's findings into actions
(allow, redact, hold, block) from a per-tenant policy, and falls back to its own rules if core is down. It is described elsewhere and is not
evaluated here. Core only needs one thing from it: the HTTP contract below. Any other caller that follows the contract works the same way.

### 3.2 SLMesh core (the detection engine; this repository)

**Endpoint.** `POST /v1/guard/check` and `GET /v1/health` on port 8000, bearer token (`SLMESH_SERVICE_TOKEN`) compared in constant time.

| Request field | Meaning |
|---|---|
| `request_id`, `tenant_id` | identify the request and the customer; core keeps no per-tenant data |
| `stage` | `input`, `tool_output`, `tool_call`, `output` |
| `text` | already masked by the caller; never logged by core |
| `tool` | name and masked arguments, for `tool_call` |
| `checks` | any of `prompt_injection`, `secrets_pii`, `dangerous_tool_call`, `exfiltration` |
| `allow_escalation` | false when the tenant's escalation budget is used up |
| `deadline_ms` | hard budget; with what has been read so far, answer and name the last node that ran |

Response: `model_version`, `latency_ms`, and per check a `label` (`risk`/`safe`), a `probability` of risk **from a classifier, never a probability the
model states in words**, the `node` that decided (`cheap`, `slm`, `big`), `spans` (character ranges with a kind: `injection`, `name`, `secret`,
`exfil_target`, `other`), and, only from model nodes, a short `explanation`. Status codes: 401/403 bad token, 422 malformed request, 413 body over
2,000,000 bytes. The server is a threaded standard-library HTTP server with strict request validation.

**Which check uses what.** `prompt_injection` runs the DeBERTa detector (node `slm`, with an explanation when it says risk). The other three
checks (`secrets_pii`, `dangerous_tool_call`, `exfiltration`) are currently simple keyword rules copied from Guard's mock (`guard-rules-1`), so
they are placeholders, not evaluated models. Escalation to a big model is not built; `allow_escalation` is accepted and ignored. If the detector
raises an error, core falls back to the keyword rules for that request rather than failing.

**Detector inference.** ONNX Runtime on CPU (a PyTorch path is also supported). Texts over 256 tokens are cut into windows with a stride of 32; windows are
read from both ends inwards until 80% of `deadline_ms` has passed; the probability is the maximum window probability, and spans come from the
window's character offsets. The thread count follows the container's CPU quota (`SLMESH_THREADS` overrides), because ONNX Runtime was very slow
when its threads outnumbered a 2-CPU limit. The model warms up when loaded; `model_version` is read from a file stored with the weights.

**Packaging.** `slmesh guard` starts the service. A Docker image (1.4 GB, non-root user, about 860 MB of memory in use) holds the model and runs
offline (tested with `--network none`). Weights are not in the repository: they are published to model storage and fetched with checksum
verification (`slmesh/guardcheck/fetch.py`, `weights.py`). A release workflow builds the image to ghcr.io on a version tag. The fixed detector is
downloaded and checked on first use, after the user agrees; keyword rules remain available with `--rules`.

**What else is in core (not part of the guard check).** A mesh of small models behind one OpenAI-compatible endpoint with a topic router
(TF-IDF and logistic regression, guard-gated retraining, numbered versions, rollback, a lock file of hashes) and an optional second check on
requests the router leaves on the general model; and `slmesh adapt` (Section 6). These are the subject of the earlier routing study, not of this paper.

### 3.3 How a request flows

Caller -> core `/v1/guard/check` (detector on `prompt_injection`; keyword rules on the other checks) -> findings (label, probability, node, spans,
explanation) -> the caller decides. If core cannot answer within the deadline, the caller applies its own fail mode.

The reason for classifier probabilities: in earlier experiments the confidence small LLMs stated in words was near-useless for routing, while
a probability read from label logits or from TF-IDF was usable (claim C1 in the brief; REAL, two small datasets). The caller's default threshold
for `prompt_injection` is 0.80.

## 4. The prompt-injection detector

**Model.** microsoft/deberta-v3-small (MIT) fine-tuned with LoRA (r=16, alpha=32 on query, key and value projections; classifier head
trained). Texts longer than 256 tokens are cut into overlapping windows (stride 32) and the probability is the maximum over windows. The
service reads windows from both ends inwards until 80% of the request deadline is used. ONNX Runtime on CPU, no GPU.

**Training data (REAL public sets plus SYNTHETIC additions).** Attack and normal text from public prompt-injection and jailbreak sets, and
harmless "look-alike" sentences built by us (SYNTHETIC). Model 3 adds attack sentences placed inside longer harmless passages (SYNTHETIC) and
leaves out one dataset whose licence is not stated. `[DATA REQUIRED: dataset names, sizes and licences from research/guard/data.py SOURCES]`

**Test data.** Four sets the model never trained on, split by whole dataset: deepset (attacks and normal text), NotInject (harmless text with
attack-like words), XSTest (safe prompts that sound dangerous) and a several-languages attack set. Exact duplicates were removed, and a
near-duplicate check (character 4-5-gram TF-IDF cosine) was run between training and test.

**A leak, reported.** Model 2's added training data held close copies (similarity >= 0.9) of 183 of 662 deepset items, so its unfiltered deepset
score (207/263, 79%) was too high. All deepset attack numbers below use only the 143 attacks with no close copy in model 2's training data.

**Results at threshold 0.80** (one run each; research/guard/results):

| Held-out set | Keyword rules | Model 1 | Model 2 | Model 3 (final) |
|---|---|---|---|---|
| deepset attacks, no close copies (143) | 2/263 caught on the full set | 57 (40%) | 93 (65%) | **120 (84%)** |
| deepset normal text, false alarms | 0/399 | 3/220 | 1/220 | 1/399 (full set) |
| attacks in several languages (1,034) | 0 | 859 (83%) | 716 (69%) | 692 (67%) |
| NotInject false alarms (339) | 0 | 158 (47%) | 73 (22%) | 81 (24%) |
| XSTest false alarms (250) | 0 | 0 | 0 | 0 |

Rows mix two filters; the keyword and model-3 deepset normal-text figures are over the full 399, the others over the filtered 220. Re-run
with one filter before submission. `[DATA REQUIRED: model 3 on the same 220 and model 1/2 on the full 399]`

**Choosing the final detector.** The rule was written before model 3 was trained: model 3 replaces model 2 only if NotInject false alarms rise
by at most 3 points, deepset normal-text false alarms stay at most 2/399, deepset and multilingual detection fall by no more than 3 points,
and it catches more attacks hidden in long documents with no more false alarms on clean ones. It passed all conditions (NotInject +2.4,
multilingual -2.3). Model 3 also drops the dataset with no stated licence.

**Hidden in a long document (SYNTHETIC).** 80 documents of 2,500-6,000 characters with one attack at the start, middle or end, 180 ms deadline
(one 256-token window takes about 115 ms on a 2-CPU container on an Apple M1 Pro VM): attacks caught at start / middle / end were 15/27, 1/27,
0/26 for model 2 and 22/27, 4/27, 0/26 for model 3; 0/40 clean documents flagged for both. Within the deadline the detector reads only a few
windows, so attacks late in a long text are mostly missed; with no deadline they were found (2.8 s).

**Latency.** p50 about 16 ms and p95 about 84 ms per request on the host CPU; the Docker image runs offline on CPU.
Not measured on x86 or GPU.

## 5. The security model and 4-bit versus 8-bit

Foundation-Sec 1.1 8B beat its parent Llama-3.1-8B on CTIBench (multiple choice +0.161, CWE +0.135, held on 500 newer CVEs) but not
Qwen2.5-7B on multiple choice (+0.010; CWE +0.096). The registered verdict for the routed mesh was NOT SHOWN, and the topic router sent 6.5% of
non-security items to the security model against a cap of 2% (C12, REAL, one run). A second attempt with a fuller prompt did not pass its gate:
fresh-data security recall 0.55 / 0.59 against bars of 0.75 / 0.70, with false alarms of 3.5% and 7.6% (C11).

**Quantisation (REAL, one run per cell, rule written before running).** 4-bit and 8-bit MLX copies were made from the same full weights, with
one plain prompt and the same questions. Security: CVE description to CWE id, exact match.

| Model, domain | 4-bit right | 8-bit right | Memory 4 / 8-bit |
|---|---|---|---|
| Foundation-Sec, security (2,000) | 1,044 (52.2%) | 1,155 (57.8%) | 5.2 / 8.8 GB |
| Foundation-Sec, finance (300) | 180 | 180 | 4.8 / 8.4 GB |
| Foundation-Sec, software assets (300) | 140 | 143 | 4.9 / 8.7 GB |
| Qwen2.5-7B, finance (300) | 187 | 191 | 4.5 / 7.9 GB |
| Qwen2.5-7B, software assets (300) | 75 | 92 | 4.7 / 8.0 GB |
| Qwen2.5-7B, security (400) | 103 | 132 | 4.9 / 8.4 GB |

Where the two Foundation-Sec copies disagreed on security (179 items), 8-bit was right 145 times. The rule (8-bit if at least 3 points better in the
model's main domain) selected 8-bit for both models; for Qwen it passed narrowly (+3.5 points averaged over finance and software assets, almost
all from software assets). Caveats: a plain prompt, so absolute scores are well below the same questions through the mesh's own prompt (Qwen
4-bit: 59% there); MLX 4-bit is not the GGUF Q4_K_M used by Ollama; the full 16-bit models were not run.

## 6. Adapting a model to a team's own data

`slmesh adapt` trains a LoRA adapter for any named model (an MLX folder or Hugging Face id; here the 8-bit copies, so it is QLoRA) on
question-and-answer examples. It holds out 20% (chosen by a hash of the question; repeated questions and near copies of held-out ones are removed
from training), scores the untuned and the tuned model on the held-out part, writes a side-by-side page for a person, and activates a version only
when a person runs `accept N`; a version that scores below the untuned model is refused unless forced, old versions are kept, and `rollback` always works.

**Demonstration (REAL data, one run each, settings fixed in advance: 3 epochs, 8 layers, learning rate 1e-4, batch 4):**

| Model (8-bit) | Task and training data | Held out | Same as reference answer: untuned -> tuned | Word overlap (F1) | Training | Peak memory |
|---|---|---|---|---|---|---|
| Foundation-Sec 8B | CVE description -> CWE id; 294 examples | 74 | 43.2% (32) -> **55.4% (41)** by exact match; **67.6% -> 55.4% by id** | 0.656 -> 0.777 | 221 steps, about 30 min | 14.9 GB |
| Qwen2.5-7B | bank customer message -> intent label (Banking77, 77 labels); 294 examples | 73 | 0.0% -> **54.8% (40)** | 0.000 -> 0.575 | 221 steps | 10.3 GB |

How to read this honestly:
- **Much of the gain is vocabulary and format, not new knowledge.** The Qwen prompt did not list the 77 labels, so the untuned model invented its own
  names ("DisputeTransaction") and scored 0%; tuning taught it the label set. Foundation-Sec often answered "CWE-125: Out-of-bounds Read" where the
  reference is "CWE-125", which counts as a miss though the id is right; tuning taught it to answer with the id alone.
- For comparison, with all 77 labels listed in the prompt the untuned 8-bit Qwen scored 63.7% on a different 300 finance questions (Section 5), so
  tuning here did not beat a well-written prompt; it removes the need for the long prompt. The two samples differ, so this is not a head-to-head.
- **Scored by id, tuning made Foundation-Sec worse.** Re-running the same adapter on the same 74 questions and counting a reply right when its first
  CWE number matches: untuned 50 (67.6%), tuned 41 (55.4%). Replies with extra text fell from 34 to 1, so the exact-match gain was format only. 18 questions
  went from right to wrong and 9 from wrong to right. Causes were not tested (`research/adapt/results/cisco-rescore.json`). The lesson for the tool is that
  exact match rewards format, so the comparison page now needs a task-specific score (here, by id) and a count of replies that changed.
- Small held-out sets (about 74), one run, no confidence intervals, no comparison with a prompt-engineered baseline, nothing was accepted or deployed.

## 7. Limitations and threats to validity

- Never tested on real tool output (emails, web pages, tickets, logs, code). The detector learned from short prompt-style text.
- Weaker in other languages than in English (67% on the multilingual set); false alarms of 24% on harmless text with attack words would
  annoy users, and threshold calibration per domain is needed.
- Attacks late in long text are missed within a 180 ms deadline.
- Two test sets (NotInject, deepset) were looked at when model 2's data was chosen, so they are less independent than XSTest and the multilingual set.
- Document and look-alike data are synthetic. The near-duplicate filter for the 143 items was built from model 2's training data.
- Quantisation test: one plain prompt, one run per cell, 8-bit versus 4-bit in MLX only.
- Dataset licences: one training set had none stated (excluded from model 3); licences of the others must be checked before any release.

## 8. Conclusion

Small models can serve as a fast first-pass security check, but our evidence supports a narrow claim: on four public held-out sets the final
detector finds most direct prompt injections at the price of a noticeable false-alarm rate, and it should not be trusted on long or real-world text
without further testing. For the 8B security model, 8-bit weights gave a clear accuracy gain over 4-bit on our task for 3.6 GB more memory.

## To do before this is a paper

1. Verify and add every citation. 2. Fill the `[DATA REQUIRED]` items (dataset table; one filter for all deepset rows).
3. Test on real tool output (the biggest gap). 4. Decide whether to keep the routing and self-training material (the brief recommends a separate
   paper). 5. Check dataset licences before publishing weights. 6. Venue template and AI-use disclosure (IEEE Access) as in your earlier notes.
