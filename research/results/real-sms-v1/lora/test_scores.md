### All test messages (n=120)

| arm | accuracy [95% CI] | miss | false alarm | log-loss | ROC-AUC | conf ECE | conf AUROC |
|---|---|---|---|---|---|---|---|
| LoRA-Qwen3-0.6B | 1.000 [0.969, 1.0] | 0.000 | 0.000 | 0.006 | 1.000 | 0.005 | nan |
| base Qwen3-0.6B (logit) | 0.825 [0.747, 0.883] | 0.208 | 0.153 | 0.615 | 0.882 | 0.123 | 0.738 |
| TF-IDF-LR | 0.942 [0.884, 0.971] | 0.062 | 0.056 | 0.112 | 0.994 | 0.063 | 0.981 |

### Low-overlap subset (n=108; max Jaccard to any training text < 0.5)

| arm | accuracy [95% CI] | miss | false alarm | log-loss | ROC-AUC | conf ECE | conf AUROC |
|---|---|---|---|---|---|---|---|
| LoRA-Qwen3-0.6B | 1.000 [0.966, 1.0] | 0.000 | 0.000 | 0.006 | 1.000 | 0.006 | nan |
| base Qwen3-0.6B (logit) | 0.815 [0.731, 0.877] | 0.243 | 0.155 | 0.651 | 0.860 | 0.126 | 0.740 |
| TF-IDF-LR | 0.935 [0.872, 0.968] | 0.081 | 0.056 | 0.124 | 0.992 | 0.070 | 0.979 |
