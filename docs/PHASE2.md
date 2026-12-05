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
