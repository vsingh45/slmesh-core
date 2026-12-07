# Phase 2: measure and improve answers, on every model

Not started as an experiment: nothing here is registered, and no gain is claimed.

- **Question.** For each task, which model answers best, and does any change to the request raise that?
- **Models.** All nodes, not only the security specialist: the general model, the small model, other local models, users' own models.
- **CWE shortlist (development only so far).** `research/cwe_shortlist/`: a TF-IDF classifier trained on 2022-2024 CVEs proposes ten
  CWE ids; the model chooses among ids, ids with a past CVE, or ids with MITRE's definitions (CWE list 5.0, not committed). On 500
  development CVEs the official id was the classifier's first choice 54% of the time and in its first ten 84%.
- **Before any claim:** tune on development items, write the pass mark in research/PLAN.md, test once on unused items.
- **Other ideas, untried:** LoRA on the specialist, a trained classifier node for fixed-label tasks, letting the general model reason
  before it answers, skill files per node (built; their effect on answer quality is not measured).

## Goal

A proper open-source tool for small language models: tell a user which local model to use for which task, from measurements.

## Steps (agreed 2026-12-05)

0. Finish the CWE development run, including the arm with definitions.
1. Development baseline of every local base model, plain prompts: `research/phase2/baseline.py` (weakness mapping, security and
   general multiple choice, Banking77 intent, smishing; 200 development items each; a TF-IDF classifier beside them where there is
   training text). Tuned models and the function-calling model are left out. Finance, health and software asset management are not
   covered: there is no real labelled data for them here.
2. On the best models, try changes to the request (shortlist, reasoning first, skill files), on development items.
3. Register the pass mark in research/PLAN.md.
4. One final test on unused items.
5. Add to the tool only what passes.
6. Build NVD lookup, optional and off by default (see "NVD lookup and fresh labels" below). Retraining on newer NVD data comes
   after it.

## NVD lookup and fresh labels

Built 2026-12-06: lookup of the official CWE for a CVE id in the request (`slmesh/lookup.py`, docs/auto.md), off by default,
offline unless the mesh file says so; its effect on answer quality is not measured. Not built: similar-CVE examples and refreshing the bank.

- Optional and off by default; trusted sources only (the National Vulnerability Database to begin with).
- A CVE that already has an official CWE: show that label instead of asking a model.
- A new, unlabelled one: fetch similar labelled CVEs and show them to the model as past examples.
- Newly labelled CVEs can refresh the example bank and the TF-IDF classifier; accept an update only if it does at least as well on a
  held-back set. Models are not trained on their own answers.
- Risks to handle: a query sent online reveals what is being investigated; fetched text is untrusted and must be treated as data, never
  as instructions.
- Evaluation must not use lookup on test items whose official label is already published, or the answer leaks.

## Planned, not built: when to train the security model on newer NVD data

1. Check: once a week, fetch new NVD CVEs that have an official CWE.
2. Refresh cheaply, every time: the past-example bank and the TF-IDF classifier (kept only if no worse on the held-back set).
3. Measure: the live model on a slice of the newest CVEs that is never trained on.
4. Train the model (LoRA) only on a trigger: accuracy on that slice has fallen by a set margin, or enough new labelled CVEs have
   piled up (first guess 2,000). Both values need testing before they are defaults.
5. Accept only if better: the new version must beat the live one on the held-back slice by a stated margin; otherwise the live one
   stays. Rollback must be possible.

Open points: fine-tuning the Foundation-sec 8B model has not been tried (it may fit a 32 GB Mac; the training-format download is
likely over 2 GB, so ask first); NVD labels can arrive or change after publication; the held-back slice must move forward with time
without ever having been trained on.

## Result (2026-12-06)

Baseline of 9 models on 5 tasks (development items) and the registered final test P2-CWE both ran; see `research/PLAN.md`. CWE definitions in the request:
Cisco 48.3% -> 62.8% on 400 unused CVEs (+14.5, interval +10.0 to +19.0), passed. Built into the tool as `cwe_examples` on `security_cwe` nodes
(numpy shortlist; tested separately, P2-CWE2: 48.3% -> 58.8%, +10.5, interval +6.0 to +15.0, passed. Qwen2.5-7B with the same prompt 54.5%; Cisco ahead by 4.3 points, interval 0.0 to +8.8, not shown). Development only, no claim: the same prompt raised llama3.1:8b 78 -> 132,
qwen2.5-7B 76 -> 120, gemma4:e4b 76 -> 120 of 200. Not done: final tests of other models and tasks, similar-CVE examples, bank refresh from new NVD labels, LoRA on newer NVD data.
Phase 2 closed 2026-12-07.
