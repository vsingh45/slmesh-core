# 4-bit vs 8-bit (written 2026-12-11, before any run)

Question: does the 8-bit copy of a model answer better than the 4-bit copy of the same model, enough to justify twice the memory?

- Both copies are made by the same tool (`mlx_lm convert`, group size 64) from the same full-precision weights, then run by the same
  engine (mlx-lm) with the same prompt, temperature 0. The full-precision model itself is not run.
- Test: the first 400 items of `research/phase3/items/security_p31.txt` (CVE description -> CWE id, exact match), same for every model.
- Reported: accuracy of each, the items where they differ (4-bit right / 8-bit right), memory and time per answer.
- Decision rule: 8-bit becomes the default only if it is right on at least 3 points more items out of 100 than 4-bit (12 of 400); otherwise
  4-bit stays the default. One run, no changes to items or prompt after seeing results.
- Note: this is MLX 4-bit, not the GGUF Q4_K_M that Ollama and llama-server use today, so the numbers do not transfer exactly.

## Wider test (plan written 2026-12-11, before the Cisco runs and before any finance or software-asset run)

Models: Qwen2.5-7B-Instruct and Foundation-Sec-1.1-8B-Instruct, each as MLX 4-bit and 8-bit made from the full weights (group size 64).
Domains: security (CVE description -> CWE id, first 400 of security_p31), finance (Banking77 intent, first 300 of finance_p31) and
software assets (licence rows, first 300 of sam_p31), each with the prompt and label list the mesh uses for that domain (security
above used a plain prompt, so its absolute scores are lower than the mesh's).
Rule, per model: 8-bit becomes that model's default if it is right on at least 3 points more items than 4-bit in the domain that model is
mainly used for (Cisco: security; Qwen: finance and software assets, averaged); the other domains are reported, not decided on.
One run per cell; no change to items, prompts or rule after seeing results. Battery must be charging for the whole run.

## Cisco: extensive test (added 2026-12-11, while the first 400 were running and before any Cisco score was seen)

Cisco Foundation-Sec is the model for the main use (security), so its 4-bit vs 8-bit test is larger than Qwen's:
1. The 400 above (security_p31, first 400), then the rest of security_p31 (800 in all), then all 1,200 of security_p31b (newer CVEs, a
   different slice), so 2,000 questions per copy. Answers go to `~/slmesh-work/quant/cisco-{4,8}bit-b.jsonl` for the p31b part.
2. Finance (300) and software assets (300) with the mesh prompts, as in the wider plan above, to see what 8-bit does outside security.
3. Report per slice, so a difference that appears in only one slice is shown as that.
Rule: 8-bit becomes Cisco's default if it is right on at least 3 points more of the 2,000 security questions (60), with the paired
difference's 95% bootstrap interval above zero; otherwise 4-bit. One run per cell; nothing changed after seeing scores.

### Cisco security result (2,000 questions per copy, one run, 2026-12-11)

| Slice | 4-bit right | 8-bit right | only 4-bit right | only 8-bit right |
|---|---|---|---|---|
| security_p31, first 400 | 180 | 204 | 8 | 32 |
| security_p31, 401-800 | 159 | 196 | 6 | 43 |
| security_p31b, 1,200 | 705 | 755 | 20 | 70 |
| **all 2,000** | **1,044 (52.2%)** | **1,155 (57.8%)** | 34 | 145 |

8-bit is right on 111 more (5.5 points), against 60 needed. Among the 179 questions where they differ, 8-bit is right on 145 (the 95% interval of
the difference, from a normal approximation, is about 111 +/- 26, so it excludes zero). Rule met: 8-bit is Cisco's default for security. Memory 8.8 GB vs 5.2 GB;
time per answer about 2.0 s for both. The prompt is a plain one, not the mesh's own, so absolute scores are lower than in the mesh.

### Amendment before the finance and software-asset runs (2026-12-11)

The mesh's own prompts use a shortlist step that this script does not have, so finance (77 Banking77 intents) and software assets
(12 licence classes) use one plain prompt that lists every label, the same for all four copies (Qwen and Cisco, 4-bit and 8-bit). The first
300 items of finance_p31 and sam_p31 are used. An answer counts as right if the label it names (longest label found in the reply) equals
the true one. Rule as stated above, per model; Cisco's default is decided on security, so these two domains are reported, not decided on.

### Finance and software-asset results (300 questions each, plain prompt, one run, 2026-12-11)

| Model, domain | 4-bit right | 8-bit right | only 4-bit right | only 8-bit right |
|---|---|---|---|---|
| Cisco, finance | 180 (60.0%) | 180 (60.0%) | 14 | 14 |
| Cisco, software assets | 140 (46.7%) | 143 (47.7%) | 11 | 14 |
| Qwen, finance | 187 (62.3%) | 191 (63.7%) | 10 | 14 |
| Qwen, software assets | 75 (25.0%) | 92 (30.7%) | 8 | 25 |
| Qwen, security (400, earlier) | 103 (25.8%) | 132 (33.0%) | 3 | 32 |

Memory: Cisco 4.8-4.9 GB (4-bit) vs 8.4-8.7 GB (8-bit); Qwen 4.5-4.7 GB vs 7.9-8.0 GB. Time per answer 3.2-3.6 s (long prompts), 8-bit about 0.1 s slower.

Rule applied: Cisco's default is decided on security (above): 8-bit. Qwen's default is decided on finance and software assets, averaged: 4-bit 262/600
(43.7%), 8-bit 283/600 (47.2%), +21 right (+3.5 points) against 3 needed: 8-bit, narrowly, and almost all of it from software assets (+17); in
finance alone the gap is 4 items (+1.3 points) and for Cisco outside security it is 0 and +3. Where the answers differ the split is 24 vs 39 (Qwen, both domains).
Limits: one plain prompt; 300 items per cell; software-asset scores are low for both models, so it says little about how well either does that task in the mesh.
