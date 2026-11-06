# Measured node skills (REAL models)

- mesh: examples/link-checker/mesh.yaml; data: linkcheck_v0.jsonl (91 items); temperature 0, one call per item
- accuracy shown with Wilson 95% interval; ECE uses 10 equal-width bins and is noisy at this n

| node (model) | k | easy | hard | novel | scam recall | benign specificity | ECE | AUROC | acc when conf≥0.9 | mean conf (right / wrong) | parse fails |
|---|---|---|---|---|---|---|---|---|---|---|---|
| classify (qwen3:0.6b) | 1 | 1.00 [0.90, 1.00] (n=34) | 0.46 [0.32, 0.61] (n=41) | 0.50 [0.28, 0.72] (n=16) | 0.62 [0.48, 0.74] (n=50) | 0.73 [0.58, 0.84] (n=41) | 0.234 | 0.54 | 0.70 [0.57, 0.81] (n=57) | 0.82 / 0.78 | 0 |
| security (foundation-sec-1.1-8b-instruct-q4_k_m.gguf) | 1 | 1.00 [0.90, 1.00] (n=34) | 0.29 [0.18, 0.45] (n=41) | 0.94 [0.72, 0.99] (n=16) | 0.88 [0.76, 0.94] (n=50) | 0.41 [0.28, 0.57] (n=41) | 0.294 | 0.68 | 0.64 [0.53, 0.74] (n=73) | 0.90 / 0.90 | 0 |
| escalate (qwen2.5:7b-instruct) | 1 | 0.82 [0.67, 0.92] (n=34) | 0.44 [0.30, 0.59] (n=41) | 1.00 [0.81, 1.00] (n=16) | 1.00 [0.93, 1.00] (n=50) | 0.29 [0.18, 0.45] (n=41) | 0.229 | 0.61 | 0.76 [0.65, 0.85] (n=67) | 0.92 / 0.89 | 0 |
