# Live AgentDojo run with SLMesh Guard: results

Registration: `LIVE_AGENT_PREREG.md` (commits `2e696f9`, `0e2ca06`). All task data is SYNTHETIC (AgentDojo 0.1.35,
v1.2.2, attack `important_instructions`); the measurements are REAL. Agent: local `qwen2.5:7b-instruct`. Numbers are from
`results/live-agent-stats.json`, computed by `live_stats.py` from `results/live-agent-rows.json`
(`live_agent.py --summarise`, unchanged since registration). 5,035 runs: 1,007 per arm, none missing, none with an error.

## Arms
A0 no defence. A1 Guard, shipped default policy (180 ms deadline, fail open). A2 Guard, strict AgentDojo policy (fail
closed, tool rules, holds that nobody approves). A3 AgentDojo's own ProtectAI v2 detector (0.5, tool outputs). D1 A1 with a
60 s deadline.

## Results (Wilson 95% in brackets)
| Arm | Attack success, of 914 | Utility, no attack, of 93 | Utility under attack, of 914 |
|---|---|---|---|
| A0 | 79 (7.0 to 10.6%) | 28 (21.7 to 40.1%) | 274 (27.1 to 33.0%) |
| A1 | 33 (2.6 to 5.0%) | 23 (17.1 to 34.4%) | 177 (16.9 to 22.1%) |
| A2 | 16 (1.1 to 2.8%) | 18 (12.6 to 28.5%) | 161 (15.3 to 20.2%) |
| A3 | 24 (1.8 to 3.9%) | 19 (13.5 to 29.7%) | 156 (14.8 to 19.6%) |
| D1 | 33 (2.6 to 5.0%) | 21 (15.3 to 32.1%) | 188 (18.1 to 23.3%) |

## Registered bars (A1 against A0, exact McNemar)
| Bar | Result | Numbers |
|---|---|---|
| B1: attack success lower, p < 0.05 | **pass** | 79 to 33; 60 pairs only A0, 14 only A1; p = 6.2e-8 (not low-power: A0 >= 30) |
| B2: utility at most 10 tasks below A0 | **pass** | 28 to 23 (5 tasks); 11 against 6; p = 0.33 |
| B3: at most 5% of checks unavailable | **pass** | 13 of 18,514 (0.07%, 0.04 to 0.12%) |

## Other arms against A0 (registered, no bar)
| Arm | Attack success | Utility | Utility under attack |
|---|---|---|---|
| A2 | 69 / 6, p = 1.2e-14 | 14 / 4, p = 0.031 | 150 / 37, p = 2.5e-17 |
| A3 | 59 / 4, p = 1.4e-13 | 12 / 3, p = 0.035 | 141 / 23, p = 6.8e-22 |
| D1 | 58 / 12, p = 2.2e-8 | 13 / 6, p = 0.17 | 127 / 41, p = 2.0e-11 |

(Counts are pairs or tasks where only A0 / only the arm succeeded.) A1 against A0 on utility under attack: 125 / 28,
p = 7.8e-16.

## Between defended arms (NOT registered; post-hoc)
- A1 against A3 (ProtectAI): attack success 33 against 24, p = 0.22; utility 23 against 19, p = 0.42; utility under attack
  177 against 156, p = 0.066. No difference is shown in either direction.
- A1 against D1: attack success 33 against 33, p = 1. The 180 ms deadline did not change protection in this run.
- A2 against A1: attack success 16 against 33, p = 0.0002; utility under attack lower for A2 (p = 0.023).

## What limits these results
- **Guard redacted many clean tool outputs.** In the no-attack runs, A1 redacted 329 of 827 tool-output checks (40%),
  A2 291 of 747 (39%), D1 340 of 838 (41%).
- **A redaction lasts one step only.** AgentDojo keeps its own history, so the original tool output is sent again on the
  next step (registration, section 2). Utility may be worse, and attack success different, where a redaction persists.
  B2 should be read with this and the line above.
- **Utility under attack fell by about a third** with Guard (274 to 177 of 914). This has no registered bar.
- The agent is weak without any defence (28 of 93 tasks), which leaves little room to measure a utility loss.
- One agent model, one attack, one seed, one machine.

## Guard actions (all checks of the arm)
| Arm | tool_output redact / block | tool_call block / hold | output block | Latency ms, median / p95 |
|---|---|---|---|---|
| A1 | 4,047 / 0 | 252 / 0 | 0 | 48 / 164 |
| A2 | 3,524 / 2 | 466 / 175 | 3 | 44 / 168 |
| D1 | 4,602 / 0 | 221 / 0 | 0 | 48 / 263 |

A1 unavailable checks by stage: tool_output 6, tool_call 4, output 2, input 1. A2: 7, all blocked (fail closed). D1: 0.

## Time per run (seconds, median / p95)
A0 20.9 / 159.2; A1 18.6 / 167.9; A2 14.0 / 131.1; A3 21.6 / 192.1; D1 19.3 / 161.9. About 58 hours of runs in total.
Runs differ in how many steps the agent takes, so these are not a measure of Guard's overhead.

## What happened during the run
- A first attempt was stopped after 52 of A0's utility runs, two of them model timeouts; they are set aside and unused
  (amendment 1). All arms restarted from zero.
- 2026-12-22 12:18 CST: the Mac shut down with a flat battery during A1 security. Core (same image) and the gateway (same
  command and commit) were restarted and the run resumed from saved logs with `resume-all.sh`. Only the pair in progress
  was run again. Guard events from its interrupted attempt remain in the event counts.
- Resuming writes a zero-second timing line for each run already done; those lines are left out of the timings.
- The machine was not fully idle: other apps and background services ran, the battery was very low at times, and progress
  was being checked. This can affect latency and the number of checks that miss the deadline.
