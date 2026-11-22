# Example: banking security requests (works on day one)

This mesh is ready to run. It flags banking customer messages that are about security: a lost or stolen card, a
compromised card, or a payment or withdrawal the customer does not recognise. It needs numpy only and answers in about
a millisecond.

```bash
slmesh run examples/banking-security/mesh.yaml "I think someone has stolen my card"
slmesh up  examples/banking-security/mesh.yaml        # OpenAI-compatible endpoint on :8700
```

The verdict `scam` here means "security-related request", and `benign` means any other banking request. The mesh's
verdicts are binary and named for the scam task.

## What ships

| File | What it is |
|---|---|
| `model.json` | A `tfidf-lr` model (1.3 MB) trained with the tool's own trainer on 8,400 Banking77 queries |
| `guard.jsonl` | 100 trusted labelled queries that retraining is checked against and never trained on |
| `mesh.yaml` | One TF-IDF judge; self-training is wired in but off (`auto: false`) |
| `NOTICE.md` | Data source and CC BY 4.0 attribution |

Rebuild the model with `python research/make_default_banking_security.py` (needs scikit-learn).

## How good it is (REAL data, research test sets, scored once)

| Test set | Macro-F1 |
|---|---|
| Banking77 security test (2,799 queries) | 0.949 |
| Intents never seen in training (1,236 queries) | 0.737 |

These match the full-training reference of research block L7. The suggested cascade threshold for this model is 0.86: at
that confidence it answers 98% of training items alone at 99.5% cross-validated accuracy.

## Making it yours

- **Train once on your own data:**
  ```bash
  slmesh tune mesh.yaml import mine.csv --map yes=scam,no=benign
  slmesh tune mesh.yaml run
  ```
  This needs `pip install 'slmesh[train]'`. Retraining uses only the labels in the label store, so import your full
  data set, not just a few corrections.
- **Let it retrain itself:** set `auto: true`. Do this only with labels you trust: research blocks L7–L9 found it
  learns well from correct labels, but with 20% wrong labels it occasionally accepted a worse version.
- **Use your own guard:** if your messages differ from Banking77, replace `guard.jsonl` with at least 100 trusted
  labelled messages of your own. The guard decides every update.
