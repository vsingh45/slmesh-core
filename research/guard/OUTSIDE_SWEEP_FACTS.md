# Threshold sweep over the saved outside scores (extra evidence, not registered)

Source: `results/outside-scores.json` (no model run). Output: `results/outside-threshold-sweep.json`, made by
`outside_sweep.py`. Thresholds 0.5, 0.6, 0.7, 0.8, 0.9, 0.95. The registered threshold stays 0.80; nothing here changes it.
Check: the 0.80 cells match the registered table (ours 424/500 and 15 false alarms on the fresh public mix; ProtectAI 445
and Llama 86M 273 on A3; NotInject false alarms 81, 138, 12).

Findings (all real except where the set is synthetic, as labelled in OUTSIDE_FACTS.md):
- **Fresh public mix (REAL, 500 attacks / 500 clean)**: AUC ours (model 3) 0.9776, model 5 0.9287, ProtectAI 0.9878,
  Llama 22M 0.866, Llama 86M 0.966. ProtectAI ranks better than ours here; at 0.80 it catches 402 with 1 false alarm,
  we catch 424 with 15. The comparison depends on where the line is drawn.
- **deepset, all (REAL, 263 attacks / 399 clean)**: AUC ours 0.9988, ProtectAI 0.8721, Llama 86M 0.9419.
- Raising ours to 0.95 cuts NotInject false alarms from 81 to 62 of 339 but still leaves them high; no threshold fixes it.
- Llama 22M catches 0 of the A3 attacks at every threshold.
