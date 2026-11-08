# Measured node skills (REAL models)

- mesh: examples/link-checker/mesh.yaml; data: smishing_v0_test.jsonl (120 items); temperature 0, one call per item
- accuracy shown with Wilson 95% interval; ECE uses 10 equal-width bins and is noisy at this n

| node (model) | k | easy | hard | novel | scam recall | benign specificity | ECE | AUROC | acc when conf≥0.9 | mean conf (right / wrong) | parse fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| classify (qwen3:0.6b) | 1 | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | 0.75 [0.61, 0.85] (n=48) | 0.90 [0.81, 0.95] (n=72) | 0.332 | 0.36 | 0.74 [0.62, 0.84] (n=58) | 0.70 / 0.86 | 0 |
| security (foundation-sec-1.1-8b-instruct-q4_k_m.gguf) | 1 | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | 0.98 [0.89, 1.00] (n=48) | 0.92 [0.83, 0.96] (n=72) | 0.045 | 0.75 | 0.97 [0.92, 0.99] (n=108) | 0.92 / 0.84 | 0 |
| escalate (qwen2.5:7b-instruct) | 1 | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | nan [nan, nan] (n=0) | 1.00 [0.93, 1.00] (n=48) | 0.53 [0.41, 0.64] (n=72) | 0.215 | 0.64 | 0.83 [0.73, 0.90] (n=72) | 0.87 / 0.84 | 0 |
