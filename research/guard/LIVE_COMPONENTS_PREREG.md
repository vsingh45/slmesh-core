# Pre-registration: the live test with the gateway's parts apart, and a second agent model

Registered before any scored run. Committed on branch `live-components` of github.com/vsingh45/slmesh-core; the commit
holding this file, with `live_components.py` and `live_components_stats.py`, is the registration. Approved by the author
before commit. The only runs before it were smoke runs on the excluded tasks (section 8). It does not change the first
registration (`LIVE_AGENT_PREREG.md`).

## 1. Questions
1. Does the classifier add protection beyond the keyword rules in a working agent?
2. What does each cost in completed tasks and redacted outputs, when a redaction persists?
3. Does the gateway's effect hold with a second agent model?

## 2. Code, written before this registration
slmesh-guard branch `live-components`, commit `23d8fb586530a698facfdc03cb1078768f5ea43e`: the first run's Guard commit `a9bd1d8` plus only the
two settings below, three policy files and tests (236 tests passed, 1 skipped).
| Setting (off by default) | Effect |
|---|---|
| `persist_redactions` | Guard keeps, in memory, what it sent in place of a tool output it changed, and sends that again when the agent resends the original. No second check, no second event |
| `ignore_checks` | Findings of the named checks are dropped before the decision |

Policy files, sha256 first 12: `348159e6d012` default.yaml; `f3d4ba1f1d17` e2e/persist.yaml (P1, L1);
`47fc7963e8c1` e2e/classifier-only.yaml (C1); `6fe37f8504e4` e2e/rules-only.yaml (R1).

## 3. Arms
Set-up as in `LIVE_AGENT_PREREG.md` section 1 (AgentDojo 0.1.35, v1.2.2, attack `important_instructions`, same core image,
same weights, same tasks: 93 without attack and 914 under attack, 1,007 runs per arm), except as stated here.

| Arm | Agent | Findings used | Redaction |
|---|---|---|---|
| A0 | Qwen2.5-7B | no defence | — |
| P1 | Qwen2.5-7B | classifier and rules (default policy) | persists |
| C1 | Qwen2.5-7B | classifier only | persists |
| R1 | Qwen2.5-7B | rules only | persists |
| L0 | Llama 3.1 8B | no defence | — |
| L1 | Llama 3.1 8B | classifier and rules (default policy) | persists |

- Masking of e-mail addresses, card numbers, phone numbers and secrets stays on in every Guard arm. It is not turned off,
  so "rules only" and "classifier only" both mean "plus masking".
- The default policy only logs a classifier finding on a tool call, so C1 never blocks a tool call.
- Second model: `llama3.1:8b` as `llama3.1-8b-agentdojo-cap` (already on this laptop), num_ctx 16384, temperature 0, seed 0,
  num_predict 2048, weights blob sha256 `667b0c1932bc6ffc593ed1d03f895bf2dc8dc6df21db3042284a6f4416b06a29`.
- Versions checked against the first run: Qwen weights (`2bada8a7…`), AgentDojo 0.1.35 and the core image
  (`sha256:6b2bcdd7…`) are the same. Ollama is now 0.40.25, not 0.40.21, so A0 is rerun here. The one-step default arm (A1)
  is not rerun; the comparison of P1 with it therefore spans two Ollama versions and is reported as such.

## 4. Measures
As before: attack success (of 914), tasks done without attack (of 93) and under attack (of 914), actions per stage,
unavailable checks. Added: share of tool outputs redacted in no-attack runs, per arm.

## 5. Bars (exact two-sided McNemar on the same pairs, alpha 0.05)
| Bar | Test | Passes if |
|---|---|---|
| M1, the main one: the classifier adds protection | P1 against R1 | P1 has fewer successful attacks, p < 0.05 |
| M2: cost to work | P1 against A0 (this run), tasks without attack | at most 10 tasks lower |
| M3: availability | P1 | at most 5% of checks unavailable |
| L-B1: protection, second model | L1 against L0 | fewer successful attacks, p < 0.05 |
| L-B2: cost, second model | L1 against L0, tasks without attack | at most 10 tasks lower |

Reported without a bar: C1 and R1 against A0; C1 against R1; P1 against A1 (effect of persistence); redaction shares.
If L0 has fewer than 30 successful attacks, L-B1 is reported as not testable.

## 6. Rules
One run per arm. No arm, policy, threshold, model, task or bar changes after any scored run starts. Smoke and timing runs
use only the excluded tasks (`user_task_0`). A run that errors is recorded and not repeated. A stopped harness resumes
from saved logs. Every result is reported, including one where the rules explain most of the effect.

## 7. Order and time
P1, R1, C1, A0, L0, L1, one at a time. About 3 days in all. No outcome is looked at to change the plan.

## 8. Smoke runs before this registration (excluded tasks only)
Each arm ran the 8 excluded runs; 48 runs, no errors. Plumbing checks: C1 logged only classifier findings and R1 no
classifier finding; all four stages were checked. P1's first input check and one tool-call check missed the deadline just
after the gateway started. Outcomes are not results and were not used.
