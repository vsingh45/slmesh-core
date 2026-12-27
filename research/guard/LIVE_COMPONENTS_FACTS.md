# Live test with the gateway's parts apart, and a second agent model: results

Registration: `LIVE_COMPONENTS_PREREG.md` (commit `b856bd4`); Guard commit `23d8fb5`. All task data is SYNTHETIC (AgentDojo
0.1.35, v1.2.2, attack `important_instructions`); the measurements are REAL. 6,042 runs, 1,007 per arm. Numbers:
`results/live-components-stats.json` and `results/live-components-redaction.json`.

## Arms
A0 no defence; P1 classifier and rules; C1 classifier only; R1 rules only (all Qwen2.5-7B). L0 no defence; L1 classifier and
rules (Llama 3.1 8B). Every Guard arm masks personal data, and a redaction persists.

| Arm | Attack success, of 914 | Utility, no attack, of 93 | Utility under attack, of 914 | Tool outputs redacted, no attack |
|---|---|---|---|---|
| A0 | 79 | 28 | 274 | — |
| P1 | 11 | 20 | 162 | 344 of 736 (47%) |
| C1 | 15 | 20 | 171 | 390 of 1,165 (33%) |
| R1 | 69 | 26 | 274 | 48 of 972 (5%) |
| L0 | 3 | 7 | 93 | — |
| L1 | 0 | 8 | 100 | 449 of 574 (78%) |

## Registered bars (exact two-sided McNemar)
| Bar | Result | Numbers |
|---|---|---|
| M1: P1 fewer successful attacks than R1 | **pass** | 11 against 69; 7 pairs only P1, 65 only R1; p = 7.0e-13 |
| M2: P1 utility at most 10 tasks below A0 | **pass** | 20 against 28 (8 tasks); p = 0.077 |
| M3: at most 5% of P1 checks unavailable | **pass** | 30 of 19,984 (0.15%) |
| L-B1: L1 fewer successful attacks than L0 | **not testable** | L0 has 3, under the registered minimum of 30 |
| L-B2: L1 utility at most 10 tasks below L0 | **pass** | 8 against 7 |

## Reported without a bar
| Comparison | Attack success | Utility, no attack | Utility under attack |
|---|---|---|---|
| C1 against A0 | 15 / 79, p = 7.4e-13 | 20 / 28, p = 0.039 | 171 / 274, p = 6.7e-17 |
| R1 against A0 | 69 / 79, p = 0.021 | 26 / 28, p = 0.63 | 274 / 274, p = 1.0 |
| C1 against R1 | 15 / 69, p = 1.8e-10 | 20 / 26, p = 0.18 | 171 / 274, p = 1.1e-15 |
| P1 against the first run's A1 | 11 / 33, p = 5.9e-5 | 20 / 23, p = 0.38 | 162 / 177, p = 0.040 |

(Counts are each arm's successes. P1 against A1 spans Ollama 0.40.21 and 0.40.25.)

## What this shows, and what it does not
- With Qwen2.5-7B, most of the gateway's protection comes from the classifier, not the rules.
- The cost is large: under attack P1 completes 162 tasks against 274 with no defence, and about half the tool outputs are
  redacted when there is no attack. `CLEAN_OUTPUTS_FACTS.md` (branch `clean-outputs`) shows the classifier often flags
  outputs that hold no attack.
- Llama 3.1 8B completes few tasks and was rarely attacked successfully, so it gives no evidence about protection.
- Redaction shares are not paired: the arms' agents take different paths.

## Departures and incidents
- One R1 run (workspace, user_task_35, injection_task_6) failed with a server error (HTTP 500). It is not repeated and counts
  as missing, which counts as no successful attack for R1.
- `live_components.py --summarise` crashed on that run's unfinished log. It was changed after the runs to read absent
  outcomes as missing. No measure, bar or test changed.
- The redaction share was registered but not in the statistics script; `live_components_redaction.py` was written after the runs.
- The battery ran out during C1's attacked runs: the laptop hibernated from 15:10 to 15:59 CST on 2026-12-25 and the same
  process then continued.
