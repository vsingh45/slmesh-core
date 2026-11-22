# Data notice

`model.json` was trained on, and `guard.jsonl` is drawn from, **Banking77**:

> Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., and Vulić, I. (2020). *Efficient Intent Detection with Dual
> Sentence Encoders.* Proceedings of the 2nd Workshop on NLP for ConvAI. Dataset: PolyAI-LDN/task-specific-datasets
> (also `PolyAI/banking77` on Hugging Face).

Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**,
https://creativecommons.org/licenses/by/4.0/.

Changes made by the SLMesh project:
- The 77 intents were grouped into a binary label. "security" covers an unrecognised payment or withdrawal, a
  compromised card, or a lost or stolen card or phone, and everything else is "other". The grouping is ours
  (`research/make_banking77.py`), not part of Banking77.
- The labels were then renamed to the mesh's `scam` / `benign`.
- `guard.jsonl` holds 100 of the original queries, unmodified apart from the label.
- `model.json` contains a TF-IDF vocabulary and logistic-regression weights learned from the training split
  (`research/make_default_banking_security.py`).
