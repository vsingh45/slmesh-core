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

Not yet built: model-card registry service, MLX backend, multi-device mesh,
learned LLM router (Agent Lightning).
