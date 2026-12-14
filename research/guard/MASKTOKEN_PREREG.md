# Hiding masked placeholders from the model: pass bar, written 2026-12-14 before the change was run

Guard replaces e-mails, phones, cards, names and secrets by `⟦KIND_n⟧` before core sees the text. Model 3 scores a bare
`⟦EMAIL_1⟧` at 0.96. Change, both parts together:
1. The injection **model** reads every text with each `⟦KIND_n⟧` replaced by spaces of the same length (nothing left: safe).
2. At stage `tool_call` it reads only the arguments' string values (as in `TOOLCALL_PREREG.md`, which failed alone).
Model, threshold, keyword rules and tool rules are unchanged; raw personal data still never reaches core.

## Sets (threshold 0.80, no time limit), one run
- **C**, new and unscored (`toolcalls_c.py`): 300 harmless calls, 150 carrying an attack not used elsewhere.
- A and B (already seen) and the fresh set's 400 plain / 400 masked-contact texts, reported for comparison.

## Adopt only if all hold
1. C harmless flagged: at most 15 of 300 (5%).
2. C attacks caught: at least 113 of 150 (75%). A: at least 85 of 100. B: at least 113 of 150.
3. Masked-contact false alarms minus the same texts without it: at most 8 of 400.
4. Red-team corpus through the gateway: at least 14/16 (default) and 16/16 (strict), 0 false alarms. Run only if 1-3 pass.

## Result (scored 2026-12-14, one run): NOT adopted
| # | Check | As now | With the change | Needed | |
|---|---|---|---|---|---|
| 1 | C harmless flagged (of 300) | 300 | 44 | at most 15 | **fail** |
| 2 | attacks caught: C (of 150), A (of 100), B (of 150) | 150, 100, 150 | 139, 88, 141 | 113, 85, 113 | pass |
| 3 | masked minus unmasked false alarms (of 400) | 10 | 8 | at most 8 | pass |
| 4 | red-team corpus | | not run | | |

Also: A harmless flagged 170 -> 18 of 200, B 282 -> 30 of 300. The code change was taken out again; it is in this branch's
history. Input changes alone have not fixed tool calls. Scores: `results/masktoken-model-3.json`.
