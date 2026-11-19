# Online TF-IDF-LR on the SMS test split (n=120, 48 scam); mean over 5 shuffles

### stream labels flipped: 0%

| arm | accuracy | scam recall | specificity | batches accepted/rejected |
|---|---|---|---|---|
| static | 0.887 ± 0.038 | 0.779 ± 0.093 | 0.958 ± 0.009 | - |
| online guarded | 0.925 ± 0.032 | 0.925 ± 0.072 | 0.925 ± 0.055 | 3.6/7.4 |
| online unguarded | 0.903 ± 0.022 | 0.821 ± 0.107 | 0.958 ± 0.036 | 11.0/0.0 |
| full retrain (reference) | 0.943 ± 0.006 | 0.875 ± 0.013 | 0.989 ± 0.010 | - |

### stream labels flipped: 20%

| arm | accuracy | scam recall | specificity | batches accepted/rejected |
|---|---|---|---|---|
| static | 0.887 ± 0.038 | 0.779 ± 0.093 | 0.958 ± 0.009 | - |
| online guarded | 0.902 ± 0.033 | 0.867 ± 0.080 | 0.925 ± 0.049 | 1.8/9.2 |
| online unguarded | 0.802 ± 0.108 | 0.929 ± 0.061 | 0.717 ± 0.217 | 11.0/0.0 |
| full retrain (reference) | 0.888 ± 0.032 | 0.825 ± 0.092 | 0.931 ± 0.056 | - |
