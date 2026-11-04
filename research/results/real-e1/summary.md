# SLMesh routing experiments

- backend: REAL (examples/link-checker/mesh.yaml)
- data: linkcheck_v0.jsonl (91 items), seeds: [42]
- cost units: classifier 1, security 8, big 40 (relative)
- runtime: 5.7s

### E1 — all  (mean ± std over 1 seeds)

| arm | accuracy | miss_rate | false_alarm_rate | cost_per_req | escalation_rate | p95_ms |
|---|---|---|---|---|---|---|
| B-small | 0.707 ± 0.000 | 0.324 ± 0.000 | 0.268 ± 0.000 | 1.0 ± 0.0 | 0.000 ± 0.000 | 197.1 ± 0.0 |
| B-sec | 0.613 ± 0.000 | 0.147 ± 0.000 | 0.585 ± 0.000 | 8.0 ± 0.0 | 0.000 ± 0.000 | 10244.3 ± 0.0 |
| Rules cascade | 0.693 ± 0.000 | 0.206 ± 0.000 | 0.390 ± 0.000 | 4.3 ± 0.0 | 0.000 ± 0.000 | 2661.9 ± 0.0 |
| Learned (LinUCB) | 0.680 ± 0.000 | 0.176 ± 0.000 | 0.415 ± 0.000 | 5.6 ± 0.0 | 0.000 ± 0.000 | 9108.0 ± 0.0 |
| Post-class (LinUCB) | 0.733 ± 0.000 | 0.235 ± 0.000 | 0.293 ± 0.000 | 2.2 ± 0.0 | 0.000 ± 0.000 | 2528.9 ± 0.0 |

### E1 — final third  (mean ± std over 1 seeds)

| arm | accuracy | miss_rate | false_alarm_rate | cost_per_req | escalation_rate | p95_ms |
|---|---|---|---|---|---|---|
| B-small | 0.760 ± 0.000 | 0.273 ± 0.000 | 0.214 ± 0.000 | 1.0 ± 0.0 | 0.000 ± 0.000 | 208.0 ± 0.0 |
| B-sec | 0.720 ± 0.000 | 0.182 ± 0.000 | 0.357 ± 0.000 | 8.0 ± 0.0 | 0.000 ± 0.000 | 9433.3 ± 0.0 |
| Rules cascade | 0.760 ± 0.000 | 0.182 ± 0.000 | 0.286 ± 0.000 | 5.5 ± 0.0 | 0.000 ± 0.000 | 2700.3 ± 0.0 |
| Learned (LinUCB) | 0.760 ± 0.000 | 0.182 ± 0.000 | 0.214 ± 0.000 | 6.4 ± 0.0 | 0.000 ± 0.000 | 7476.5 ± 0.0 |
| Post-class (LinUCB) | 0.800 ± 0.000 | 0.182 ± 0.000 | 0.214 ± 0.000 | 2.3 ± 0.0 | 0.000 ± 0.000 | 2472.6 ± 0.0 |
