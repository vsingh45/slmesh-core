# Measured node skills (REAL models)

- mesh: examples/link-checker/mesh.yaml; data: smishing_v0.jsonl (300 items); temperature 0, one call per item
- accuracy shown with Wilson 95% interval; ECE uses 10 equal-width bins and is noisy at this n

| node (model) | k | easy | hard | novel | scam recall | benign specificity | ECE | AUROC | acc when conf≥0.9 | mean conf (right / wrong) | parse fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| classify (qwen3:0.6b) | 1 | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | 0.77 [0.68, 0.83] (n=120) | 0.87 [0.82, 0.91] (n=180) | 0.308 | 0.42 | 0.75 [0.68, 0.81] (n=145) | 0.71 / 0.82 | 0 |
| security (foundation-sec-1.1-8b-instruct-q4_k_m.gguf) | 1 | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | 0.99 [0.95, 1.00] (n=120) | 0.89 [0.84, 0.93] (n=180) | 0.056 | 0.77 | 0.97 [0.94, 0.98] (n=276) | 0.93 / 0.85 | 0 |
| escalate (qwen2.5:7b-instruct) | 1 | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | 1.00 [0.97, 1.00] (n=120) | 0.51 [0.43, 0.58] (n=180) | 0.216 | 0.64 | 0.82 [0.76, 0.87] (n=179) | 0.87 / 0.84 | 0 |
