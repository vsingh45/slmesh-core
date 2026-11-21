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
| T2 | Document the TF-IDF-first cascade as a recommended cheap setup, with how to pick its threshold | Research L6 passes, consistent with block G (smishing) | waiting on L6 |
| T3 | Threshold helper: pick the cascade threshold from cross-validated TF-IDF confidences (no test data) | L6 passes | waiting on L6 |
| T4 | Multi-class judges: a verdict with N labels through nodes, cascade and guard | L5 multiclass result (is a 0.6B LoRA useful on 77 intents?) | waiting on L5 |
| T5 | Scheduled, guard-gated full retraining for `tfidf-lr` (instead of per-batch SGD) | A research test; block H found per-batch updates did not help and full retraining did (not yet tested with a guard) | not registered |
| T6 | LoRA adapter serving helper (fuse, then import into Ollama) wired into `slmesh tune` | Block I checked it by hand; needs a repeatable test | to plan |
| T7 | Agent Lightning trainer (reward-based, uses implicit feedback) | Its 1.0 API checked; research E5 | later (v0.3) |

Not planned for now: model-card registry service, multi-device mesh, community node registry (still on the long-term list).

## What would change this plan

- If L6 fails (the cheap first pass loses accuracy or rarely answers on its own), T2 and T3 are dropped and the LoRA model
  stays the single judge on that task.
- If L5 shows the small LoRA model is not ahead of TF-IDF on 77 intents, T4 waits for a stronger result before the mesh
  gains multi-class support.
