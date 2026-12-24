# Baselines on our windows: pass bar (registered 2026-12-24, before any 256-window score; drafted 2026-12-21)

Second review: "score the baselines with the same windows". Registered outside scores read the baselines in **512-token
windows overlapping 32** (`outside_score.py`); our models read **256-token windows overlapping 32**.

Plan: score ProtectAI v2 and Llama Prompt Guard 2 (22M, 86M) again on the same 18 sets, masked and unmasked as before, with
**256-token windows overlapping 32** and the highest window probability, torch on CPU, same code and revisions. Nothing else
changes. Reported next to the registered 512 numbers at threshold 0.80 and in the sweep; the registered numbers stay the
headline. No threshold is chosen from these scores. Extra evidence, labelled unregistered-extra.

Reading rule: if a baseline's catch or false-alarm count moves by more than 5% of the set between the two window sizes on any
headline set, the paper says the window size matters for that comparison.

Runs only after the live run ends (CPU). One run per model. Result JSON and scripts are committed; no weights, no data.
