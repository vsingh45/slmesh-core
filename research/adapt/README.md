# slmesh adapt: demonstration (2026-12-12)

`make_demo_data.py` builds 400 security and 400 finance rows; `demo-mesh.yaml` names the models (8-bit copies from research/quant).
Run: `slmesh adapt demo-mesh.yaml security run --data security.csv` (and `general` with finance.csv). One run each, nothing accepted.

| Model (8-bit) | Data | Trained / held out | Same as reference: untuned -> tuned | F1 | Peak memory |
|---|---|---|---|---|---|
| Foundation-Sec 8B | CVE -> CWE id | 294 / 74 | 43.2% -> 55.4% | 0.656 -> 0.777 | 14.9 GB |
| Qwen2.5-7B | Banking77 message -> intent | 294 / 73 | 0.0% -> 54.8% | 0.000 -> 0.575 | 10.3 GB |

Caveats: Qwen's prompt did not list the 77 labels, so untuned 0% is mostly "does not know the label names"; Foundation-Sec's untuned answers
often add the weakness name after the id, which exact match counts as wrong. Small held-out sets, one run.
