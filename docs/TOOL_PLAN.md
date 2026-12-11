# SLMesh core tool plan

End-to-end overview: [`docs/PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md).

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
| Inference engines by hardware | `slmesh engines`: hardware detection and engine suggestions, `engines start` (guarded launcher), `engines verify` (conformance and timing check; baseline measured on `mlx_lm.server` only); backend shorthands `llama-cpp`, `mlx`, `vllm`, `sglang`; vllm and sglang unverified (no GPU); `docs/serving.md` | `engines.py`, `config.py` |
| Model pre-flight and confirmed fetch | `slmesh doctor` (nodes, trainer base model, disk), `slmesh models pull` (size, disk check, confirmation), trainers offline unless `allow_download`; `docs/serving.md` | `preflight.py`, `models.py`, `cli.py` |
| Cross-platform LoRA | `peft-lora` trainer (transformers + peft; CUDA, MPS or CPU; extra `peft`), same options, scoring and `tune serve` as `mlx-lora`; docs in `docs/peft-lora.md` | `learn/trainers/peft_lora.py` |
| Router feedback and replay | Durable feedback events (`learn.events`), opt-in route exploration with logged propensities (`learn.explore`), offline replay with matched and IPS rewards, and a reward guard for routers (`RewardGuard`); design and the headroom gate in `docs/AGL_RL_DESIGN.md` | `learn/events.py`, `planner/explore.py`, `learn/replay.py`, `learn/reward_guard.py` |
| Scaffold only | Agent Lightning hook (not verified end-to-end); the `agl-rl` trainer wrapper is written and unrun (see `docs/agent-lightning.md`) | `learn/agent_lightning.py` |

Current limits:
- **Binary tasks only in the mesh.** Judges and the cascade work on scam / not scam. The trainer can score many labels
  (`score_multiclass`), but nodes, the cascade and the guard do not yet handle a multi-class verdict.
- **LoRA serving.** `slmesh tune serve` fuses the active adapter and imports it into Ollama (T6). The mesh config is not
  edited for you, and there is no llama.cpp GGUF path (`mlx_lm.fuse --export-gguf` refuses Qwen3).
- Automatic retraining is `tfidf-lr` only, and `slmesh tune rollback` in another shell takes effect on the next `slmesh up`.

## Next tool steps (in order)

| # | Step | Gate (research result needed first) | Status |
|---|---|---|---|
| T1 | Update README roadmap and `docs/architecture.md` to match the code | none | to do |
| T2 | Document the TF-IDF-first cascade as a recommended cheap setup, with how to pick its threshold | Research L6 passes, consistent with block G (smishing) | **done**: README "Recommended cheap setup: TF-IDF first" |
| T3 | Threshold helper: pick the cascade threshold from cross-validated TF-IDF confidences (no test data) | L6 passes | **done**: the `tfidf-lr` trainer stores a suggested `cascade.small_conf` (L6 rule, target 0.995); `slmesh tune status` prints it. It does not edit the config |
| T4 | Multi-class judges: a verdict with N labels through nodes, cascade and guard | L5 multiclass result (is a 0.6B LoRA useful on 77 intents?) | on hold: L5 found LoRA roughly tied with TF-IDF (0.884 vs 0.888), not ahead |
| T5 | Scheduled, guard-gated full retraining for `tfidf-lr` (instead of per-batch SGD) | A research test; block H found per-batch updates did not help and full retraining did; L7 tested it with the guard (learns from clean labels; not safe yet with noisy labels) | clean-label case supported by L7 |
| T6 | LoRA adapter serving helper (fuse, then import into Ollama) wired into `slmesh tune` | Block I checked it by hand | **done**: `slmesh tune mesh.yaml serve [--name N]` runs `mlx_lm.fuse` then `ollama create`, records the name in the registry and deletes the 1.2 GB fused copy. Unit-tested, and run live on 2026-11-22 on block I's accepted smishing adapter: 18 s, and it produced the same Ollama model (ID `ffe919eb28b7`) as the hand-built one, which agreed with MLX on 100/100 guard messages |
| T7 | Agent Lightning trainer (reward-based, uses implicit feedback) | Its 1.0 API checked; research E5 | implemented 2026-11-25, training steps run 2026-11-29, no improvement measured: `learn/agl_router.py`, `agl_data.py`, `trainers/agl_rl.py`; not wired into Tuner |

## Self-training mode (the product goal)

Goal: a user plugs SLMesh in and it improves from use, with no training step on their side. A user who prefers can
instead train it once, with the same logic, from their own labelled file.

| # | Step | Gate | Status |
|---|---|---|---|
| S1 | Cold start: ship a pre-trained default `tfidf-lr` and a default guard set per task, so a new install works on day one | none (packaging) | **done for one task**: `examples/banking-security/` (Banking77, CC BY 4.0, our security grouping; test macro-F1 0.949). No scam-SMS default yet. The smishing corpus (Mishra & Soni, Mendeley Data) is also CC BY 4.0, so one could ship with attribution; note its known style artefacts (see its README) |
| S2 | Automatic retraining inside `slmesh up`: when `Tuner.due()` is true, retrain in the background, let the guard decide, serve an accepted version at once | Research L7–L9 | **done (opt-in)**: `learn.tune.auto: true` with the `tfidf-lr` trainer (`learn/auto.py`, `learn/trainers/tfidf_full.py`). Off by default: L7–L9 found it learns from correct labels but can occasionally accept a worse version under noisy labels |
| S3 | One-shot training from a user's labelled file, with the same guard and versioning | none | **done**: `slmesh tune mesh.yaml import FILE` (.jsonl or .csv, `--map` renames labels), then `tune run`. With `auto` on, `slmesh up` trains on the imported labels at start |
| S4 | Default to TF-IDF retraining (works on any machine); LoRA retraining only where mlx is available | S2 | TF-IDF part done (S2). Automatic LoRA retraining is not supported: the mlx trainer cannot serve its adapter in-process (see T6) |
| S5 | Learn from implicit signals (accept, undo, rephrase), not only explicit labels | Agent Lightning (T7) and research E3 / E5 | feedback events, replay and the Agent Lightning router are built; the end-to-end loop was never run |

What exists for this today: the feedback endpoint, the label store, `Tuner.due()` (enough new labels since the last
version), the guard, numbered versions and rollback. The automatic trigger now exists (S2, opt-in). The file entry point exists too (S3). A first cold-start example exists (S1, `examples/banking-security/`).

Not planned for now: model-card registry service, multi-device mesh, community node registry (still on the long-term list).

## What would change this plan

- If L6 fails (the cheap first pass loses accuracy or rarely answers on its own), T2 and T3 are dropped and the LoRA model
  stays the single judge on that task.
- If L5 shows the small LoRA model is not ahead of TF-IDF on 77 intents, T4 waits for a stronger result before the mesh
  gains multi-class support.
