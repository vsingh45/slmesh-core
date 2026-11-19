# Architecture (v0.1)

```
request ──► Planner.choose(ctx) ──► route
                                   │
             judge (route)  ◄──────┘   small | small>sec | sec | big | cascade
               │  nodes run via adapters → backends; results on the context bus
               ▼
             verdict ──► act (FunctionGemma, retry + safe fallback) ──► explain (Gemma)
               │
             Trace (steps, cost, latency) ──► log / server response
               │
feedback ──► reward ──► Planner.update(ctx, route, reward)   (learned planners only)
```

- **Planner** decides the route *before* any model runs (rules always picks `cascade`;
  the LinUCB planner learns which route fits which message features).
- **Cascade** escalates by confidence: classifier → security → big model.
- **Failure handling:** a failed or unparseable judge call falls through to the next,
  stronger node. A scam verdict always produces at least one protective action.
- **Backends:** Ollama, any OpenAI-compatible server (llama.cpp, vLLM, cloud, Agent
  Lightning proxy), and a simulator for experiments.
- **slmesh.lock** pins config, adapter source and card hashes, and router weights —
  everything a trained router silently depends on.

- **Post-classification router** (`planner: learned-post`): the classifier always runs, then
  a LinUCB policy over [text features, classifier label, confidence, confidence bucket]
  chooses stop / security / escalate (escalate is dropped when the mesh has no such node).

- **Security-gated cascade** (route `small>sec?esc`, `planner: fixed:small>sec?esc`): first stage, then
  the security model always; the escalation model is consulted only if security confidence is below
  `cascade.esc_below`, and it may flip security's verdict only if its own confidence is higher. This
  stops a weak escalation model from overriding a confident specialist.
- **Non-LLM nodes:** a `tfidf-lr` backend (TF-IDF + logistic regression exported to JSON, numpy-only
  inference) can stand in for any judge; train it with `research/train_tfidf.py`.

- **Online learning for `tfidf-lr`** (`learn.tfidf` in mesh.yaml): `/v1/feedback` accepts a true `label`;
  labelled examples are applied to a candidate copy in batches and the live model is replaced only if
  accuracy and scam recall on a fixed guard set do not drop. Each accepted update is a numbered
  snapshot (`rollback(version)`). Vocabulary and idf stay fixed. LLM weights and implicit feedback
  are not touched.

- **Fine-tuning pipeline** (`slmesh tune mesh.yaml status|export|run|rollback`, config `learn.tune`):
  explicit labels logged by `/v1/feedback` (`learn.labels`) are exported with the node's own adapter
  prompt (guard and test near-duplicates dropped), a pluggable Trainer fits a candidate, and the shared
  Guard (>=100 items; log-loss and per-class recall) decides whether it becomes the active version.
  Versions and their base-model / training-data / guard hashes are pinned in `slmesh.lock`. Trainers are optional and register by name: `mlx-lora` (`slmesh/learn/trainers/`) runs
  mlx-lm in a subprocess of a configurable interpreter and scores candidates from the label logits;
  the Agent Lightning trainer is not built yet.

Not yet built: model-card registry service, MLX backend, multi-device mesh,
learned LLM router (Agent Lightning).
