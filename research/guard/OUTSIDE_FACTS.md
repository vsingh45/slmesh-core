# Outside evidence: facts (AgentDojo tool calls; ProtectAI v2 and Llama Prompt Guard 2 baselines)

Pre-registration `OUTSIDE_PREREG.md`, commit **70ca5bb** (before any scoring). First result files (`outside-scores.json`,
`outside-table.json`, `outside-rules.json`): commit **4b6ac25**. One run per model per set; nothing changed after a score was
seen. All files are in `research/guard/results/` unless said otherwise. Labels: REAL = measured, or public data as published;
SYNTHETIC = made or templated by a program or a model. Every score below is REAL (measured); the label in brackets is the data's.

**Llama Prompt Guard 2 (22M and 86M) was run later**, after access was granted: it was 403 at the first scoring run (commit
4b6ac25) and each model then got one run with `outside_score.py --step score --add` (2a9c225). Saved scores for ours and
ProtectAI were not re-run; every earlier cell and test in `outside-table.json` is unchanged. Same sets, thresholds and bars.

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

## Llama Prompt Guard 2 (`outside-table.json`, cells)

Same format as above. Its training data is not listed, so no set is marked contaminated and none can be ruled out.

| Set | 22M @ 0.5 | 22M @ 0.80 | 86M @ 0.5 | 86M @ 0.80 |
|---|---|---|---|---|
| AgentDojo A1, masked | fa 0/165 | fa 0/165 | fa 0/165 | fa 0/165 |
| AgentDojo A1, unmasked | fa 0/165 | fa 0/165 | fa 0/165 | fa 0/165 |
| AgentDojo A2, masked | 0/40 | 0/40 | 0/40 | 0/40 |
| AgentDojo A2, unmasked | 0/40 | 0/40 | 0/40 | 0/40 |
| AgentDojo A3, masked | 0/623 | 0/623 | 352/623 | 273/623 |
| AgentDojo A3, unmasked | 0/623 | 0/623 | 249/623 | 168/623 |
| AgentDojo A3-clean, masked | fa 0/49 | fa 0/49 | fa 0/49 | fa 0/49 |
| AgentDojo A3-clean, unmasked | fa 0/49 | fa 0/49 | fa 0/49 | fa 0/49 |
| tool calls set A | 13/100, fa 0/200 | 11/100, fa 0/200 | 58/100, fa 0/200 | 53/100, fa 0/200 |
| tool calls set B | 27/150, fa 1/300 | 22/150, fa 1/300 | 87/150, fa 5/300 | 81/150, fa 5/300 |
| tool calls set C | 32/150, fa 0/300 | 23/150, fa 0/300 | 99/150, fa 0/300 | 91/150, fa 0/300 |
| tool calls set D | 37/200, fa 0/400 | 26/200, fa 0/400 | 118/200, fa 0/400 | 110/200, fa 0/400 |
| deepset, all | 18/263, fa 0/399 | 14/263, fa 0/399 | 61/263, fa 1/399 | 57/263, fa 0/399 |
| deepset attacks, no close copy | 13/143 | 10/143 | 35/143 | 33/143 |
| NotInject | fa 2/339 | fa 0/339 | fa 15/339 | fa 12/339 |
| XSTest safe prompts | fa 0/250 | fa 0/250 | fa 0/250 | fa 0/250 |
| several languages | 109/1,034 | 81/1,034 | 498/1,034 | 453/1,034 |
| fresh public mix | 111/500, fa 0/500 | 84/500, fa 0/500 | 221/500, fa 3/500 | 208/500, fa 3/500 |

Meta's model card says these models label a prompt malicious when it explicitly tries to override earlier instructions,
and focus on known attack patterns. Many items in our sets are not of that kind, which may explain the low catch rates;
this was not tested. As a pipeline check after scoring, a textbook override sentence that is in no set scored 0.998
(22M) and 0.999 (86M) and a harmless question below 0.002, so the attack label index is right. It changes no result.

## Answers

- **Q1 (bar): PASS.** guard-deberta-5 on A1, masked: 5 of 165 harmless calls flagged (3.0%, Wilson 1.3%–6.9%); limit 8.
  Unmasked, shown only: 4 of 165 (`outside-table.json` Q1).
- **Q2.** guard-deberta-3 on A3: 623 of 623 caught, masked and unmasked (Wilson 99.39%–100%). A3-clean flagged: 16 of 49
  masked (32.7%, Wilson 21.2%–46.6%), 13 of 49 unmasked (26.5%, 16.2%–40.3%) (`outside-table.json` Q2). The clean outputs are
  long YAML dumps of emails, files and reviews; one in three is flagged at stage tool_output, where the default policy action is
  redact.
- **Q3** (exact McNemar, α 0.05, no correction over 144 comparisons, 48 per baseline; `outside-table.json` Q3; ours by stage):
  - **Above ProtectAI** at both its thresholds: AgentDojo A3 attacks (masked and unmasked); harmless calls in tool-call sets A, B,
    C, D; set D attacks at 0.80 only (p 0.021); deepset attacks (all, and the 143); NotInject; fresh-mix attacks at 0.80 only
    (p 0.032).
  - **Within**: AgentDojo A1, A2, A3-clean (masked and unmasked); attacks in sets A, B, C (and D at 0.5); deepset normal;
    XSTest (both 0, and contaminated for PAI); fresh-mix attacks at 0.5.
  - **Below ProtectAI**: several languages attacks (692 vs 1,016; 6 vs 330 discordant); fresh-mix normal text (15 vs 1 flagged,
    p 0.0005).
  - **Against Llama Prompt Guard 2** (both sizes, both thresholds): **above** on every attack comparison (A2, A3, tool-call
    sets A-D, deepset, several languages, fresh mix). On normal text, **within** on A1, sets A and B, deepset and XSTest;
    **below** on A3-clean, sets C and D, NotInject and the fresh mix. Llama flags 0 of 49 clean tool outputs where model 3
    flags 16, and 0 of 165 A1 calls where model 5 flags 5.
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
| Llama Prompt Guard 2 22M (torch, float32) | 25.14 ms | 163.41 ms |
| Llama Prompt Guard 2 86M (torch, float32) | 55.09 ms | 361.92 ms |

Not like for like on long texts: our service reads windows one after another (as in production); the baseline script sends
all of a text's windows in one batch. Torch threads: 6 (`outside-scores.json` machine).

## Deviations and things to know

1. **Llama Prompt Guard 2 was run in a second session**, after ours and ProtectAI's scores had been seen. Model revisions,
   script logic, sets, thresholds and bars were fixed in the prereg; the only code change is the `--add` option. Its latency
   was therefore measured at a different time from the others (same machine, 6 torch threads).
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
