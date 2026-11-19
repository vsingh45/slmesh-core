# Online TF-IDF-LR on the SMS test split (n=120, 48 scam); mean over 5 shuffles

### stream labels flipped: 0%

| arm | accuracy | scam recall | specificity | batches accepted/rejected |
|---|---|---|---|---|
| static | 0.862 ± 0.040 | 0.717 ± 0.087 | 0.958 ± 0.023 | - |
| online guarded | 0.862 ± 0.040 | 0.717 ± 0.087 | 0.958 ± 0.023 | 0.2/4.8 |
| online unguarded | 0.842 ± 0.042 | 0.654 ± 0.139 | 0.967 ± 0.024 | 5.0/0.0 |
| full retrain (reference) | 0.927 ± 0.024 | 0.838 ± 0.065 | 0.986 ± 0.009 | - |

### stream labels flipped: 20%

| arm | accuracy | scam recall | specificity | batches accepted/rejected |
|---|---|---|---|---|
| static | 0.862 ± 0.040 | 0.717 ± 0.087 | 0.958 ± 0.023 | - |
| online guarded | 0.867 ± 0.032 | 0.737 ± 0.054 | 0.953 ± 0.029 | 0.6/4.4 |
| online unguarded | 0.830 ± 0.072 | 0.842 ± 0.192 | 0.822 ± 0.158 | 5.0/0.0 |
| full retrain (reference) | 0.840 ± 0.030 | 0.700 ± 0.159 | 0.933 ± 0.079 | - |
