# Baselines with 256-token windows: results (BASELINE_WINDOWS_PREREG.md)

Unregistered-extra evidence; the registered 512-token numbers stay the headline. REAL measurements; AgentDojo and tool-call
sets are SYNTHETIC. One run per model. Numbers: `results/outside-table-256.json` (from `outside-scores.json` and
`outside-scores-256.json`), made by `outside_score_256.py`.

Cells that moved by more than 5% of the set (threshold 0.80; 512 -> 256). All are long-document AgentDojo A3 sets:

| Model | Set | Count | 512 | 256 |
|---|---|---|---|---|
| ProtectAI v2 | A3, masked | attacks caught of 623 | 445 | 514 |
| ProtectAI v2 | A3-clean, masked | false alarms of 49 | 20 | 24 |
| Llama PG2 86M | A3, masked | attacks caught of 623 | 273 | 192 |
| Llama PG2 86M | A3, unmasked | attacks caught of 623 | 168 | 85 |

Ours (guard-deberta-3, 256): 623/623 caught on A3, 16/49 flagged on A3-clean masked. The fresh public mix, deepset,
NotInject, XSTest and several-languages counts move by at most 1 at 0.80.

Reading: window size matters for the comparison on long documents. It does not change which model catches more on A3.
