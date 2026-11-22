# SLMesh tool plan

This is the plan for the **tool** (`slmesh/`, `examples/`, `tests/`, `docs/`). The research plan is separate:
[`research/RESEARCH_PLAN.md`](../research/RESEARCH_PLAN.md) (short) and [`research/PLAN.md`](../research/PLAN.md)
(full experiment log). Last updated 2026-11-21.

## Rules for the tool

- Core dependencies stay `pyyaml` + `numpy`; HTTP uses the standard library. Anything heavier is an optional extra.
- The tool never imports `research/`. ML frameworks (mlx) run in a subprocess of a configurable interpreter.
- A feature moves from research into the tool only after a research result supports it (see "Gates" below).
- Small steps: each change has tests, `pytest -q` passes, and it is committed on its own.

## What the tool has today (built and tested)

| Area | What exists | Where |
|---|---|---|
| Runtime | Mesh of nodes behind one OpenAI-compatible endpoint, context bus, YAML config, `slmesh.lock` | `mesh.py`, `server.py`, `config.py`, `bus.py` |
| Nodes and adapters | 5 vendor adapters, model cards (Qwen3, Gemma, FunctionGemma, Foundation-Sec, a big generalist, a LoRA Qwen3 card) | `nodes/`, `cards/` |
| Backends | Ollama, any OpenAI-compatible server, simulator, `tfidf-lr` (numpy-only inference) | `backends/` |
| Routing | Rules cascade (cheap classifier, then security model, then big model, by confidence); security-gated cascade; LinUCB learned router; post-classification router | `planner/` |
| TF-IDF first stage | `tfidf-lr` can stand in for any judge, so a TF-IDF-first cascade is already configurable | `backends/tfidf.py`, `cards/tfidf-lr.yaml` |
| Online learning | Guard-gated online updates for `tfidf-lr`, numbered snapshots, rollback | `learn/tfidf_online.py`, `learn/guard.py` |
| Fine-tuning | `slmesh tune status / export / run / rollback`; LabelStore (explicit labels only); guard decides acceptance; versions pinned in `slmesh.lock` | `learn/tune.py`, `cli.py` |
| LoRA trainer | `mlx-lora` trainer (optional), probabilities read from the model's logits; `score_multiclass` for N labels | `learn/trainers/` |
| Scaffold only | Agent Lightning hook (not verified end-to-end) | `learn/agent_lightning.py` |

Current limits:
- **Binary tasks only in the mesh.** Judges and the cascade work on scam / not scam. The trainer can score many labels
  (`score_multiclass`), but nodes, the cascade and the guard do not yet handle a multi-class verdict.
- **LoRA serving.** Ollama can serve a fused LoRA Qwen3 (checked in research block I); `mlx_lm.fuse --export-gguf` refuses Qwen3, so
  there is no llama.cpp GGUF path yet. Serving is a manual step.
- The README roadmap is out of date (it lists the MLX trainer and the TF-IDF node as future work).

## Next tool steps (in order)

| # | Step | Gate (research result needed first) | Status |
|---|---|---|---|
| T1 | Update README roadmap and `docs/architecture.md` to match the code | none | to do |
| T2 | Document the TF-IDF-first cascade as a recommended cheap setup, with how to pick its threshold | Research L6 passes, consistent with block G (smishing) | unblocked: L6 passed (2.6% of items reach LoRA, accuracy kept) |
| T3 | Threshold helper: pick the cascade threshold from cross-validated TF-IDF confidences (no test data) | L6 passes | unblocked: L6 picked t = 0.81 this way |
| T4 | Multi-class judges: a verdict with N labels through nodes, cascade and guard | L5 multiclass result (is a 0.6B LoRA useful on 77 intents?) | on hold: L5 found LoRA roughly tied with TF-IDF (0.884 vs 0.888), not ahead |
| T5 | Scheduled, guard-gated full retraining for `tfidf-lr` (instead of per-batch SGD) | A research test; block H found per-batch updates did not help and full retraining did; L7 tested it with the guard (learns from clean labels; not safe yet with noisy labels) | clean-label case supported by L7 |
| T6 | LoRA adapter serving helper (fuse, then import into Ollama) wired into `slmesh tune` | Block I checked it by hand; needs a repeatable test | to plan |
| T7 | Agent Lightning trainer (reward-based, uses implicit feedback) | Its 1.0 API checked; research E5 | later (v0.3) |

## Self-training mode (the product goal)

Goal: a user plugs SLMesh in and it improves from use, with no training step on their side. A user who prefers can
instead train it once, with the same logic, from their own labelled file.

| # | Step | Gate | Status |
|---|---|---|---|
| S1 | Cold start: ship a pre-trained default `tfidf-lr` and a default guard set per task, so a new install works on day one | none (packaging); which defaults is a research question | to plan |
| S2 | Automatic retraining inside `slmesh up`: when `Tuner.due()` is true, retrain in the background, let the guard decide, pin the version in `slmesh.lock` | Research L7 (does guard-gated scheduled retraining learn, and never get worse under noisy labels?) | partly met: L7 learns from clean labels, but with 20% wrong labels the guard let a worse version through in 2 of 5 runs. Could ship as opt-in for trusted labels; on by default only after a stronger guard passes. L8: a bigger, stricter guard was safe only by blocking learning. L9: a paired-bootstrap rule was no better than the current one. Plan: ship S2 opt-in with the existing guard, versions and rollback, documented as "better on average, not guaranteed" |
| S3 | One-shot training: `slmesh tune run` from a user's labelled file, same guard and versioning (today it reads the label store that `/v1/feedback` writes; there is no import command) | none | to do |
| S4 | Default to TF-IDF retraining (works on any machine); LoRA retraining only where mlx is available | S2 | to plan |
| S5 | Learn from implicit signals (accept, undo, rephrase), not only explicit labels | Agent Lightning (T7) and research E3 / E5 | later |

What exists for this today: the feedback endpoint, the label store, `Tuner.due()` (enough new labels since the last
version), the guard, numbered versions and rollback. What is missing is the automatic trigger, cold-start defaults and the
file entry point.

Not planned for now: model-card registry service, multi-device mesh, community node registry (still on the long-term list).

## What would change this plan

- If L6 fails (the cheap first pass loses accuracy or rarely answers on its own), T2 and T3 are dropped and the LoRA model
  stays the single judge on that task.
- If L5 shows the small LoRA model is not ahead of TF-IDF on 77 intents, T4 waits for a stronger result before the mesh
  gains multi-class support.
