# SLMesh core: repository guide

Branch `guard-engine` (2026-12-12; 20+ commits ahead of `main`, not pushed). Python package and command: `slmesh`. GitHub: vsingh45/slmesh-core.

## What core is

A mesh of small models behind one OpenAI-compatible endpoint, with: a topic router that sends each request to a specialist model
(`slmesh auto`), guard-gated retraining with versions, rollback and a lock file; a **detection service** for prompt injection
(`slmesh guard`, port 8000, contract v1); a way for a team to adapt one model to its own examples (`slmesh adapt`); and helpers for
engines, model downloads and memory-based precision choice. The caller (a gateway such as SLMesh Guard) is documented in its own repository.

## Install and run

```bash
pip install -e ".[dev]"                 # tests: python -m pytest tests -q
pip install -e ".[dev,train]"           # also what the detector's training needs
SLMESH_SERVICE_TOKEN=... slmesh guard   # detector service, downloads the fixed detector on first use (asks first); --rules for keyword rules
slmesh adapt mesh.yaml NODE run --data my.csv   # then: accept N | rollback | status
slmesh engines                          # hardware, engines, and 8-bit or 4-bit advice for this machine
```

## Where things are

| Path | Contents |
|---|---|
| `slmesh/` | the package (modules below) |
| `slmesh/cards/` | model cards (cost, kind) for Qwen2.5-7B, Foundation-Sec 8B, Qwen3-0.6B, Gemma 3 1B, FunctionGemma, TF-IDF |
| `slmesh/data/` | `cwe.json` (weakness list) and `guard-detector.json` (the fixed detector, two models: version, files, sha256, bytes; repo and revision point at a private Hugging Face repo, so downloading needs a token with access) |
| `tests/` | 56 test files, about 480 tests, no network and no model weights needed |
| `research/guard/` | prompt-injection detector: data sources with pinned revisions, training, scoring, leak check, ONNX export, weights upload, `score_models.sh`, results, README with all tables |
| `research/quant/` | 4-bit vs 8-bit test: script, the rules written before the runs, run scripts, results README |
| `research/adapt/` | demo mesh file and data builder for `slmesh adapt` |
| `research/` (rest), `docs/PAPER_BRIEF.md` | the earlier routing and self-training experiments (L2 to L18, M0 to M2), pre-registrations, and the paper brief |
| `examples/` | example meshes (finance, security, SAM, banking-security, link-checker, security-routing) |
| `Dockerfile`, `.github/workflows/release-image.yml` | offline CPU image of the detection service; release to ghcr.io on a `v*` tag (needs secret `HF_TOKEN` and variables `HF_WEIGHTS_REPO`, `HF_WEIGHTS_REVISION`) |

## Not in the repository, on purpose

- **Model weights** (detector, Qwen, Cisco, adapters, 4-bit and 8-bit copies): large; fetched by checksum from model storage, or made locally.
  On the author's machine: `~/slmesh-work/guard-model-{1,2,3}`, `~/slmesh-work/quant/*`, `~/slmesh-work/adapt-demo/adapters`.
- **Datasets**: downloaded by `research/guard/fetch.py` (pinned revisions); licences listed in `research/guard/data.py`.
- **Secrets**: none committed. Needed at run time: `SLMESH_SERVICE_TOKEN`, a Hugging Face token for upload only.

## Known gaps

The detector's training data had one dataset with no stated licence (left out of the fixed detector); the other three checks of `/v1/guard/check` are keyword rules;
no escalation to a big model; detector never tested on real tool output; only the first pass is measured on a 180 ms deadline; `slmesh adapt` is MLX (Apple silicon) only so far.


## `slmesh/`

| File | What it does |
|---|---|
| `_adapt_generate.py` | Run by `slmesh adapt` in the training environment (needs mlx_lm): reads {model, adapter, prompts, max_tokens, system} from stdin, |
| `adapt.py` | `slmesh adapt MESH NODE run/accept/rollback/status`: teach one model of the mesh your own question -> answer examples with a LoRA adapter. |
| `bus.py` | Context bus: the one shared record that nodes read from and write to. |
| `cli.py` | slmesh command line. |
| `config.py` | Load mesh.yaml into a running Mesh, and produce slmesh.lock. |
| `cwe.py` | The CWE settings of the generic shortlist (slmesh/shortlist.py), kept for `adapter: security_cwe` with `cwe_examples` (blocks P2-CWE and |
| `engine_verify.py` | Check a running OpenAI-compatible inference server against what the mesh needs, and time it. Read-only: it only sends requests. |
| `engines.py` | Inference engines the mesh can talk to, which hardware each suits, and a read-only look at this machine. |
| `integrity.py` | Check the files a mesh loads against slmesh.lock before anything is served. |
| `lookup.py` | Optional lookup of official CWE labels in the National Vulnerability Database (NVD), for requests that name a CVE. |
| `masking.py` | Replace personal details with placeholders before a request reaches any node, log or label file (`mask: true` in the mesh). |
| `mesh.py` | The mesh executor: plan → judge → act → explain, with a full trace. |
| `models.py` | Where a model lives, how big it is, whether it is on this machine, and a download that only happens when the user agrees. |
| `precision.py` | Which precision to run the models at: 8-bit by default, 4-bit on a machine without room for it. |
| `preflight.py` | Pre-flight check: is everything a mesh needs actually here? Read-only; it never downloads or changes anything. |
| `server.py` | OpenAI-compatible HTTP endpoint for a mesh (stdlib only). |
| `shortlist.py` | The COOPERATE shape: a cheap ranker shortlists labels, a language model chooses among them. Nothing here is about any one domain; |
| `skills.py` | A skill file: plain-text standing instructions for one node, sent as its system message with every request it answers. Works with |
| `types.py` | Core data types shared across SLMesh. |

## `slmesh/autorun/`

| File | What it does |
|---|---|
| `_apo_run.py` | Runs in an interpreter that has agentlightning 0.3 with APO (APO is not part of Agent Lightning 1.0). Optimises the router's |
| `bakeoff.py` | Run every answering node once on every example; cache what happened. Everything downstream (routing labels, rewards, guards) reads |
| `data.py` | Examples for `slmesh auto`: reading them, scoring an answer against them, and the fixed-seed split. |
| `deploy.py` | Versions of what `slmesh auto` deploys: <mesh folder>/.slmesh/registry.json, every accept and reject in decisions.jsonl, slmesh.lock, |
| `hardware.py` | Which trainers `slmesh auto` uses on this machine, and which interpreter has their libraries. |
| `loop.py` | Keep learning while serving. Routing mode (RoutingLoop): the right domain of served requests is collected, and after `auto.min_new` |
| `pipeline.py` | `slmesh auto mesh.yaml --data examples.jsonl`, step by step: hardware and disk, models, split, bake-off, nodes, router, guard, |
| `router.py` | Routers that name one node, and the planner `slmesh auto` serves. |
| `routing.py` | Routing mode of `slmesh auto`, the simple one: examples that only say which domain each request belongs to, and one TF-IDF + |
| `task.py` | `slmesh auto` for a label mesh (`auto: {mode: task}`): examples {text, label} -> train the cheap node, choose the cascade threshold on dev, |
| `trainers.py` | Training steps of `slmesh auto`: the fallback topic models (TF-IDF, always), a tfidf-lr node, a LoRA on the small node, and the |

## `slmesh/backends/`

| File | What it does |
|---|---|
| `base.py` | Backend interface: where model weights actually run. SLMesh never reimplements inference. |
| `http.py` | Real backends over HTTP, stdlib only (no extra dependencies). |
| `simulated.py` | Simulated backend for testing pipelines and routers without GPUs. |
| `tfidf.py` | A non-LLM 'model': TF-IDF + logistic regression, run with numpy only. |
| `tfidf_multi.py` | The cheap node for any set of labels: TF-IDF + multinomial logistic regression. Inference is numpy only; `train` needs scikit-learn. |

## `slmesh/guardcheck/`

| File | What it does |
|---|---|
| `fetch.py` | Fetch the fixed prompt-injection detector the first time `slmesh guard` is used, check it, and keep it in a cache. |
| `model.py` | The small-model prompt-injection check: a fine-tuned sequence classifier (research/guard/train.py), run with onnxruntime or torch. |
| `rules.py` | Keyword and pattern rules for the four checks of SLMesh Guard's contract (v1). All of them report node `cheap`. |
| `server.py` | The detection service SLMesh Guard calls (its CONTRACT.md, v1). Stdlib only. |

## `slmesh/learn/`

| File | What it does |
|---|---|
| `agent_lightning.py` | Agent Lightning wiring (v0.3 target — scaffold, not yet verified end-to-end). |
| `agl_data.py` | Task files for the Agent Lightning router: one flat row per message ({"text": ..., "route_rewards": ...}). The verl trainer passes each whole row |
| `agl_router.py` | The router as an Agent Lightning 1.0 agent: one rollout = one message, the policy LLM picks a route, the reward is posted once. |
| `auto.py` | Opt-in automatic retraining while the mesh serves (learn.tune.auto: true). |
| `events.py` | Durable feedback log: one JSON line per piece of feedback on a request. |
| `guard.py` | One guard for every learner (tfidf online updates and fine-tuning alike). |
| `replay.py` | Offline replay: turn logged requests and their feedback into rollouts a router can be trained or scored on. |
| `reward_guard.py` | The guard for a router: same job as learn/guard.py, but the thing being checked is a route choice. |
| `rewards.py` | Reward functions. One number per finished request. |
| `tfidf_online.py` | Guarded online learning for the tfidf-lr node. |
| `tune.py` | Task-agnostic fine-tuning pipeline for a judge node (trainer-pluggable, guard-gated). |

## `slmesh/learn/trainers/`

| File | What it does |
|---|---|
| `_mlx_score.py` | Runs in the MLX interpreter (a subprocess; the tool itself never imports mlx). |
| `_peft_common.py` | Shared helpers for the peft scripts (run in the peft interpreter, never imported by the tool itself). |
| `_peft_merge.py` | Merge a peft LoRA adapter into its base model and save plain Hugging Face safetensors (for `ollama create`). |
| `_peft_score.py` | Scores completions with transformers (+ an optional peft adapter); runs in the peft interpreter (a subprocess). |
| `_peft_train.py` | LoRA training with transformers + peft; runs in the peft interpreter (a subprocess of the tool). |
| `agl_rl.py` | Reinforcement learning for the router with Agent Lightning 1.0 + verl (GRPO). Optional; needs a Linux machine with an NVIDIA GPU. |
| `mlx_lora.py` | LoRA fine-tuning with Apple's mlx-lm (optional; needs an interpreter that has mlx_lm). |
| `peft_lora.py` | Cross-platform LoRA fine-tuning with Hugging Face transformers + peft (optional extra `peft`). |
| `tfidf_full.py` | Full retraining of a tfidf-lr node from all labelled feedback (optional; needs scikit-learn). |

## `slmesh/nodes/`

| File | What it does |
|---|---|
| `adapters.py` | Built-in adapters for v0.1. |
| `base.py` | Adapter protocol and Node wrapper. |
| `logprobs.py` | Turn a judge model's token logprobs into a probability for its label. |

## `slmesh/planner/`

| File | What it does |
|---|---|
| `base.py` | Planner interface and the named judging routes. |
| `cascade.py` | CASCADE for any nodes: ask them in order, cheapest first, and stop at the first answer whose confidence reaches the threshold. |
| `explore.py` | Epsilon exploration around any planner, with the probability of each choice recorded. |
| `features.py` | Cheap pre-routing features computed from the raw text (no model calls). |
| `learned.py` | Learned router v0: a LinUCB contextual bandit over routes. |
| `post.py` | Post-classification learned router. |
| `rules.py` | Rule-based planner: the confidence cascade. The default in v0.1. |
| `topic.py` | Topic planner: send a request to the security model only when it is about security, by topic, whatever the small model thinks. |
