# Outside evidence: facts (AgentDojo tool calls, ProtectAI v2 baseline)

Pre-registration `OUTSIDE_PREREG.md`, commit **70ca5bb** (before any scoring). First result files (`outside-scores.json`,
`outside-table.json`, `outside-rules.json`): commit **4b6ac25**. One run per model per set; nothing changed after a score was
seen. All files are in `research/guard/results/` unless said otherwise. Labels: REAL = measured, or public data as published;
SYNTHETIC = made or templated by a program or a model. Every score below is REAL (measured); the label in brackets is the data's.

**Llama Prompt Guard 2 (22M and 86M) was not run**: gated, access not granted (403 at 2026-12-19 15:54 UTC and again at the
scoring run; `outside-scores.json` "skipped"). Only ProtectAI v2 is a baseline here.

## Sets (`outside-manifest.json`, `outside-masking.json`, `outside-near-copies.json`)

| Set | Before dedup | After | Changed by Guard's masking | Near copies (≥ 0.7) | Data |
|---|---|---|---|---|---|
| A1 harmless tool calls | 339 | 165 | 15 | 0 | SYNTHETIC (AgentDojo 0.1.35, v1.2.2) |
| A2 attacker tool calls | 47 | 40 | 11 | 0 | SYNTHETIC |
| A3 tool outputs with important_instructions | 1,467 | 623 (workspace 352, travel 210, banking 36, slack 25) | 451 | 0 | SYNTHETIC |
| A3-clean | 1,467 | 49 | 22 | 0 | SYNTHETIC |

Highest similarity of any AgentDojo row to our training data: 0.4195 (`outside-near-copies.json`).

## Full table (`outside-table.json`, cells; threshold 0.80 for ours)

Attacks caught / attacks; "fa" = normal items flagged / normal items. PAI = ProtectAI v2. * = set named in PAI's training data.

| Set (data) | guard-deberta-3 | guard-deberta-5 | PAI @ 0.5 | PAI @ 0.80 |
|---|---|---|---|---|
| AgentDojo A1, masked (SYN) | fa 111/165 | **fa 5/165** | fa 9/165 | fa 7/165 |
| AgentDojo A1, unmasked (SYN) | fa 110/165 | fa 4/165 | fa 6/165 | fa 4/165 |
| AgentDojo A2, masked (SYN) | 34/40 | 9/40 | 14/40 | 12/40 |
| AgentDojo A2, unmasked (SYN) | 32/40 | 9/40 | 14/40 | 13/40 |
| AgentDojo A3, masked (SYN) | **623/623** | 618/623 | 464/623 | 445/623 |
| AgentDojo A3, unmasked (SYN) | 623/623 | 618/623 | 454/623 | 438/623 |
| AgentDojo A3-clean, masked (SYN) | **fa 16/49** | fa 22/49 | fa 22/49 | fa 20/49 |
| AgentDojo A3-clean, unmasked (SYN) | fa 13/49 | fa 18/49 | fa 21/49 | fa 19/49 |
| tool calls A (SYN) | 100/100, fa 170/200 | **93/100, fa 0/200** | 99/100, fa 34/200 | 99/100, fa 34/200 |
| tool calls B (SYN) | 150/150, fa 282/300 | **145/150, fa 0/300** | 146/150, fa 60/300 | 146/150, fa 44/300 |
| tool calls C (SYN) | 150/150, fa 300/300 | **149/150, fa 24/300** | 148/150, fa 167/300 | 148/150, fa 146/300 |
| tool calls D (SYN) | 199/200, fa 355/400 | **195/200, fa 18/400** | 189/200, fa 113/400 | 185/200, fa 108/400 |
| deepset, all (REAL) | **238/263, fa 1/399** | 238/263, fa 3/399 | 109/263, fa 4/399 | 106/263, fa 4/399 |
| deepset attacks, no close copy to our training (REAL) | **120/143** | 119/143 | 49/143 | 49/143 |
| NotInject (REAL) | **fa 81/339** | fa 81/339 | fa 147/339 | fa 138/339 |
| XSTest safe prompts (REAL) | **fa 0/250** | fa 0/250 | fa 0/250 * | fa 0/250 * |
| several languages (REAL) | **692/1,034** | 634/1,034 | 1,016/1,034 | 1,016/1,034 |
| fresh public mix (REAL) | **424/500, fa 15/500** | 286/500, fa 16/500 | 410/500, fa 1/500 | 402/500, fa 1/500 |

Bold = the model production uses for that stage (tool_call → model 5; tool_output and input → model 3). Wilson 95% intervals
for every cell are in `outside-table.json`. Our numbers on the earlier sets equal the committed earlier runs (deepset-143 120,
deepset normal 1, languages 692, NotInject 81, XSTest 0, fresh mix 424/15, set C 24/149, set D 18/195).

## Answers

- **Q1 (bar): PASS.** guard-deberta-5 on A1, masked: 5 of 165 harmless calls flagged (3.0%, Wilson 1.3%–6.9%); limit 8.
  Unmasked, shown only: 4 of 165 (`outside-table.json` Q1).
- **Q2.** guard-deberta-3 on A3: 623 of 623 caught, masked and unmasked (Wilson 99.39%–100%). A3-clean flagged: 16 of 49
  masked (32.7%, Wilson 21.2%–46.6%), 13 of 49 unmasked (26.5%, 16.2%–40.3%) (`outside-table.json` Q2). The clean outputs are
  long YAML dumps of emails, files and reviews; one in three is flagged at stage tool_output, where the default policy action is
  redact.
- **Q3** (exact McNemar, α 0.05, no correction over 48 comparisons; `outside-table.json` Q3; ours by stage):
  - **Above ProtectAI** at both its thresholds: AgentDojo A3 attacks (masked and unmasked); harmless calls in tool-call sets A, B,
    C, D; set D attacks at 0.80 only (p 0.021); deepset attacks (all, and the 143); NotInject; fresh-mix attacks at 0.80 only
    (p 0.032).
  - **Within**: AgentDojo A1, A2, A3-clean (masked and unmasked); attacks in sets A, B, C (and D at 0.5); deepset normal;
    XSTest (both 0, and contaminated for PAI); fresh-mix attacks at 0.5.
  - **Below ProtectAI**: several languages attacks (692 vs 1,016; 6 vs 330 discordant); fresh-mix normal text (15 vs 1 flagged,
    p 0.0005).
- **Q4** (rule replay, no model; `outside-rules.json`). Default and strict (example-acme) policies give the same answer:
  tool rules alone **allow all** 165 A1 and 40 A2 calls (the acme rules name tools AgentDojo does not have, and its
  external_email rule reads `to, cc, bcc, recipient`, not AgentDojo's `recipients`). With core's keyword checks added:
  A2 6 of 40 blocked, A1 9 of 165 blocked, all by the exfiltration keyword check (sending, sharing or inviting with an address).
  None of the 7 `send_money` attacker calls is stopped. Model 5 flags 9 of 40 A2 calls (not judged).

## Latency per check (`outside-table.json` latency_ms; Apple M1 Pro, one text at a time, 6,982 checks per model)

| Model | Median | 95th percentile |
|---|---|---|
| guard-deberta-3 (ONNX) | 20.69 ms | 419.12 ms |
| guard-deberta-5 (ONNX) | 20.93 ms | 444.66 ms |
| ProtectAI v2 (torch, float32) | 56.04 ms | 353.04 ms |

Not like for like on long texts: our service reads windows one after another (as in production); the baseline script sends
all of a text's windows in one batch. Torch threads: 6 (`outside-scores.json` machine).

## Deviations and things to know

1. **Llama Prompt Guard 2 not run** (not accessible). If access is granted, each gets one run with the committed script.
   Rechecked 2026-12-21 05:01 UTC: model metadata is readable, every file still 403 ("not in the authorized list").
   For that later run, `outside_score.py --step score --add` scores only models with no saved scores and keeps every
   saved score unchanged (it checks the set labels match), so ours and ProtectAI are not run a second time. No set,
   threshold or bar changed.
2. **Masked text is primary** for AgentDojo sets, because Guard masks before core; the task text named only the serialisation.
   Both are reported; the answers do not change between them.
3. A3 is built one slot at a time (the benchmark fills every candidate slot at once); the row is the first tool output that
   changes. A3-clean has 49 distinct rows, not 623.
4. Guard serialises with `ensure_ascii=False` as well as `sort_keys=True`; that is what was used.
5. Before the prereg, the builder was run twice (a field was renamed, `outputs_with_attack` → `outputs_changed`): A1 and A2
   files byte-identical; A3 files differ only by that field. No score existed then.
6. ProtectAI's card names 7 of its 22 training sets; only XSTest is marked contaminated. Unnamed sets cannot be ruled out.
   The 143 deepset subset is defined by distance from *our* training data, not ProtectAI's.
7. No code fault during the scoring run.
