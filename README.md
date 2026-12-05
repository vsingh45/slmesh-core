# SLMesh

**Connect specialist small language models from any vendor into one network. Run it locally, and let it learn from use.**

> Status: pre-alpha (v0.1.0.dev0). The runtime, adapters, rule and bandit routers, server, simulator and experiment harness work and are tested. Real-model runs are not yet verified end-to-end, and the Agent Lightning integration is written but has never been run against Agent Lightning (see Learning below).

SLMesh connects small models (Google's FunctionGemma, Cisco's security models, Qwen, Phi, Gemma and others) so they work as **one system** behind a single OpenAI-compatible endpoint. A planner splits each task, routes every step to the right specialist, and escalates to a large model only when it has to.

*MCP connects models to tools. SLMesh connects models to each other.*

---

## Why

- **Specialist small models are getting good,** but each one has its own prompt template, roles and quirks. Wiring several together is glue code everyone rewrites.
- **One big model for everything is expensive and slow,** and it can't run privately on your own device.
- **Routing is where quality and cost are decided,** and most routers are static rules. SLMesh can learn its routing from real use.

## How it works

```
            request (OpenAI-compatible API)
                        │
                ┌───────▼────────┐
                │    Planner /   │  rules → learned router
                │     Router     │
                └───┬───┬───┬────┘
          ┌─────────┘   │   └──────────┐
     ┌────▼────┐   ┌────▼────┐   ┌─────▼─────┐
     │ classify│   │security │   │   act     │   ← nodes (adapters)
     │ qwen3   │   │ fdn-sec │   │ fn-gemma  │
     └────┬────┘   └────┬────┘   └─────┬─────┘
          └──────── context bus ───────┘
                        │
              backends: Ollama · llama.cpp · MLX
                        │
            (scaffold only, not working) Agent Lightning proxy
```

## Quickstart: one command

Send each request to a specialist model or to a general one. You give example requests labelled with their domain
(`general` = no specialist), in a CSV file:

```csv
text,domain
"How is interest on my loan calculated?",finance
"I have had a headache and a fever since Monday",health
"Suggest a film for tonight",general
```

```bash
pip install -e ".[train]"
slmesh auto examples.csv --general qwen2.5:7b-instruct --specialist finance=<model> --specialist health=<model>
curl -s localhost:8700/v1/chat/completions -d '{"messages":[{"role":"user","content":"is my loan interest too high?"}]}'
```

`<model>` is an Ollama model name, or `openai:MODEL@http://host:port/v1` for a model on an OpenAI-compatible server. You need at least
200 examples, and about 35 per domain at the very least (100 or more training examples per domain is advisable). The command writes
`mesh.yaml`, checks what is missing, trains a TF-IDF + logistic regression router, lets it go live only if it passes a guard set,
prints a report per domain and serves. Afterwards: `slmesh up mesh.yaml`, `slmesh rollback mesh.yaml N`, and feedback
(`POST /v1/feedback` with `request_id` and the right `domain`) that retrains the router in guarded batches.

Limits: it needs domain labels; it checks routing only, not whether a specialist answers better than the general model; it has only
been tested on Apple silicon with stub models and synthetic rows, not against real model servers in this mode and not on real finance
or health data. Details: [`docs/auto.md`](docs/auto.md).

An **experimental advanced mode** (`slmesh auto advanced.yaml --data examples.jsonl`: bake-off, LoRA and an LLM router) is described
in the same document.

## Other ways in

Fastest start, no models to download: [`examples/banking-security/`](examples/banking-security/) is a pre-trained
TF-IDF mesh that runs with numpy only (`slmesh run examples/banking-security/mesh.yaml "my card was stolen"`).

```bash
git clone <this repo> && cd slmesh
pip install -e ".[dev,plots]"
pytest -q                                                  # 37 tests

# No GPU? Try the simulated mesh (fake models, real pipeline):
slmesh run examples/link-checker/mesh.sim.yaml "URGENT: verify your login at http://x-secure.co"

# Real models: start Ollama + llama.cpp servers (see comments in mesh.yaml), then
slmesh up examples/link-checker/mesh.yaml                  # serves http://localhost:8700/v1
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8700/v1", api_key="local")
r = client.chat.completions.create(
    model="mesh",
    messages=[{"role": "user", "content": "Is this link safe? http://secure-bank-verify.co/login"}],
)
print(r.choices[0].message.content)
```

## Config: `mesh.yaml`

```yaml
name: link-checker
backends:
  ollama:  { type: ollama, base_url: "http://localhost:11434" }
  sec:     { type: openai, base_url: "http://localhost:8081/v1" }   # llama.cpp server
  cloud:   { type: openai, base_url: "https://api.example.com/v1", api_key_env: BIG_MODEL_API_KEY }
nodes:
  classify: { model: "qwen3:0.6b",     backend: ollama, adapter: classifier, card: qwen3-0.6b }
  security: { model: "foundation-sec", backend: sec,    adapter: security,   card: foundation-sec-8b-instruct }
  escalate: { model: "your-big-model", backend: cloud,  adapter: generalist, card: big-generalist }
  # act / explain nodes: see examples/link-checker/mesh.yaml
planner: rules           # rules | learned | learned-post | fixed:small | fixed:sec | fixed:big
cascade: { small_conf: 0.85, sec_conf: 0.75 }
learn: { mode: "off", log: runs.jsonl }   # or mode: agent-lightning
```

### Recommended cheap setup: TF-IDF first

Put a `tfidf-lr` node in the `classify` slot and your trained small model in `security`. TF-IDF answers when it is
confident, and only unsure messages reach the slower model:

```yaml
backends:
  lr:     { type: tfidf-lr, path: models/tfidf.json }     # numpy only, about 1 ms per message
  ollama: { type: ollama, base_url: "http://localhost:11434" }
nodes:
  classify: { model: tfidf, backend: lr, adapter: tfidf_lr, card: tfidf-lr }
  security: { model: "qwen3-0.6b-lora", backend: ollama, adapter: security, card: qwen3-0.6b-sms-lora }
planner: rules
cascade: { small_conf: 0.81 }   # use the value `slmesh tune mesh.yaml status` suggests for your data
```

**Picking the threshold:** a model trained with `slmesh tune` (trainer `tfidf-lr`) stores a suggested `small_conf`, and
`slmesh tune mesh.yaml status` prints it. It is the smallest confidence at which cross-validated accuracy on your training
labels reaches 99.5%. Only training data is used, never the guard or test sets.

**Evidence** (research blocks G and L6, real data):

| Data | Result |
|---|---|
| Smishing SMS (block G) | Best cheap setup: 0.975 vs 0.942 for the security model alone |
| Banking77 security view (block L6) | Threshold 0.81. The cascade matched the LoRA model alone (accuracy 0.994 vs 0.993) while sending only 2.6% of messages to it |

On kinds of message the training data never covered, the gain was smaller: macro-F1 0.733 vs 0.741 for the LoRA model alone.

## Core concepts

| Concept | What it is |
|---|---|
| **Node** | A model wrapped by an adapter, exposing one standard interface. |
| **Adapter** | Hides model quirks: chat template, roles, stop tokens, output parsing. For example, FunctionGemma needs the `developer` role to enter function-calling mode. |
| **Model card** | A machine-readable description of what a node can do. Used for discovery and routing. |
| **Planner / Router** | Breaks a task into steps and assigns each step to a node. Starts as rules; can be trained. |
| **Context bus** | One message format that nodes use to pass results to each other. |
| **Backend** | Where weights actually run. SLMesh doesn't reimplement inference. |
| **Learning hook** | An Agent Lightning 1.0 integration for training the router: an agent class, task builders, an `agl-rl` trainer wrapper and a generated launcher (`docs/agent-lightning.md`). The training loop has run on a GPU with toy tasks, with no measured improvement; needs Linux with an NVIDIA GPU. |

### Adapter interface

```python
class Adapter(Protocol):
    card: ModelCard
    def format(self, step: Step, ctx: Context) -> list[Message]: ...
    def parse(self, raw: str) -> dict: ...
```

### Model card (`slmesh/cards/functiongemma-270m.yaml`)

```yaml
id: functiongemma-270m
vendor: google
params: 270M
min_memory: 800MB
capabilities: [function_calling]
input: text
output: tool_call
template: gemma-developer-role
license: gemma
```

## Checking and fetching models

The tool never downloads a model by itself. Serving models come from Ollama (`ollama pull`) or an OpenAI-compatible server you run (for example
`llama-server`); the shipped banking example needs nothing at all.

```bash
slmesh doctor mesh.yaml            # does every node's server answer and have its model? is the trainer's base model here? is there disk?
slmesh models pull hf:Qwen/Qwen3-0.6B   # the one place a download starts: shows the size, checks the disk, asks first (--yes to skip)
slmesh models pull ollama:qwen2.5:7b-instruct
slmesh engines                     # this machine's hardware, which inference engines suit it (Ollama, llama.cpp, MLX, vLLM, SGLang) and how to start each
slmesh engines start vllm --model <id>   # start one, refusing unsuitable hardware or a model that is not here
slmesh engines verify --url http://localhost:8000/v1 --model <id>   # check a running server: log-probabilities, structured output, prefix reuse, concurrency
```

Backend types `llama-cpp`, `mlx`, `vllm` and `sglang` are shorthands for an OpenAI-compatible server on that engine's default port. Only Ollama,
llama.cpp and MLX have been run for this project (on Apple silicon); vLLM and SGLang are listed but unverified, since no GPU was available.

`slmesh up` prints the same problems before it serves, but keeps serving (a missing node falls back to the next one). Training and scoring run
with the Hugging Face hub switched off unless the trainer config sets `allow_download: true`, and `slmesh tune ... run` stops with the fix if
the base model would have to be downloaded. Details and what is not covered: `docs/serving.md`.

## Learning (optional)

The Agent Lightning 1.0 integration (`slmesh/learn/agl_router.py`, `agl_data.py`, the `agl-rl` trainer; guide in `docs/agent-lightning.md`) is written from its documentation and example source. On a Mac with agentlightning 1.0.3 a real server, controller and proxy ran the agent and received its rewards (`scripts/agl_smoke.py`), On a Kaggle T4 three verl training steps ran on toy tasks with real rewards and a non-zero gradient in two of them; no improvement was measured. The older `learn: agent-lightning` hook only makes sense inside a process Agent Lightning started for one rollout, where its proxy URL is per rollout. What works today is learning from labels (`slmesh tune`, opt-in automatic retraining) and, for routers, the feedback log, route exploration with logged propensities and the replay module (`docs/AGL_RL_DESIGN.md`).

- **RL router:** the research experiment (block M2) stopped after stages 0 and 1, because no cheap learned router beat a tuned confidence threshold, so whether an RL router does better is unanswered. The Agent Lightning integration was implemented afterwards at the maintainer's request; its training loop has run on toy tasks, with no result about quality (`docs/agent-lightning.md`).
- **Rewards:** explicit (a task succeeded) or implicit (the user accepted the result, undid it, or rephrased).
- **Version your mesh:** every adapter or harness change gets baked into the trained weights. `slmesh.lock` pins the adapters, cards and router version.

### Retraining itself from labels (opt-in)

A TF-IDF judge can retrain itself from the labels sent to `/v1/feedback`. A guard set you provide decides whether each new version replaces the live one:

```yaml
learn:
  labels: labels.jsonl          # every labelled feedback is appended here
  tune:
    node: classify              # a tfidf-lr node
    dir: tune                   # numbered versions + registry
    guard: guard.jsonl          # >= 100 trusted labelled messages, never trained on
    min_new: 500                # retrain after this many new labels
    trainer: {type: tfidf-lr}   # needs: pip install 'slmesh[train]'
    auto: true                  # off unless set
```

With `auto: true`, `slmesh up` retrains in the background and switches to a version only if the guard accepts it. `slmesh tune mesh.yaml status` lists every run, and `slmesh tune mesh.yaml rollback N` restores an earlier version. The research behind it ([`research/PLAN.md`](research/PLAN.md), blocks L7–L9, real Banking77 data, simulated label noise):

- **Correct labels:** it learned as well as training on everything at once.
- **20% wrong labels:** it did better than no guard on average, but about 1 stream in 20 still accepted a worse version.

Use it with labels you trust. Leave `auto` off to retrain by hand with `slmesh tune mesh.yaml run`.

To train once from your own data instead, import a labelled `.jsonl` or `.csv` file into the same label store, then run
one guarded training:

```bash
slmesh tune mesh.yaml import my_labels.csv --text-field message --label-field verdict --map spam=scam,ham=benign
slmesh tune mesh.yaml run
```

## Research

For a one-page overview of the whole project (tool, research results, status and next steps), see
[`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md).

Everything research-related — plan, datasets, experiment runner, results — lives in
[`research/`](research/). The tool never imports from it.

```bash
python research/run.py --exp all            # simulated, ~10 s, seeds 42/7/99
python research/run.py --exp E1 --mesh examples/link-checker/mesh.yaml   # real models
```

See [`research/PLAN.md`](research/PLAN.md) for questions, protocol and pilot findings.
Simulated runs use *assumed* model skills: they test router behaviour, not real model quality.

## Roadmap

- **v0.1 (done):** 5 adapters, YAML config, rules cascade, OpenAI-compatible endpoint with feedback, Ollama + OpenAI-compatible backends, simulator, `slmesh.lock`, LinUCB learned router, research harness.
- **Done since:** real-model E1 run and skill measurement (classifier, security), post-classification learned router, `tfidf-lr` node with guarded online learning, `slmesh tune` with an MLX LoRA trainer, and opt-in automatic retraining for `tfidf-lr`.
- **Next:** a real big model for escalation, a real licensed dataset, a usable confidence signal (small-model confidences were uninformative).
- **Implemented, unverified:** the RL-trained LLM router via Agent Lightning (training steps run on a Kaggle T4 with toy tasks; no improvement measured and no result).
- **Later:** MLX backend, model-card registry, multi-device mesh (phone + laptop), community node registry.

## Repo structure

```
slmesh/
├── README.md · LICENSE (MIT) · pyproject.toml
├── slmesh/
│   ├── types.py                # Message, Step, StepResult, Trace, ModelCard
│   ├── bus.py                  # context bus
│   ├── mesh.py                 # executor: plan → judge → act → explain
│   ├── config.py               # mesh.yaml loader + slmesh.lock
│   ├── server.py               # OpenAI-compatible API + /v1/feedback
│   ├── cli.py                  # slmesh up / run / cards / lock
│   ├── nodes/                  # Adapter protocol + Qwen, Foundation-sec, FunctionGemma, Gemma, generalist
│   ├── backends/               # Ollama, OpenAI-compatible, simulated
│   ├── planner/                # rules cascade, fixed routes, LinUCB learned router
│   ├── learn/                  # rewards, Agent Lightning scaffold
│   └── cards/                  # model cards (YAML)
├── examples/link-checker/      # mesh.yaml (real), mesh.sim.yaml, sample_messages.jsonl
├── tests/                      # tool tests (no research dependency)
├── docs/                       # adapters.md, architecture.md
└── research/                   # everything research, in one place
    ├── PLAN.md                 # questions, protocol, pilot findings
    ├── run.py · metrics.py     # experiment runner (E1–E4)
    ├── make_dataset.py         # synthetic dataset generator
    ├── data/                   # datasets (linkcheck_v0.jsonl; real corpora go here)
    └── results/                # one folder per run: sim-* or real-*
```

## Contributing

The easiest first contribution is **a new node**: write an adapter and a model card, plus parse tests in `tests/`. See `docs/adapters.md`.

## License

MIT for SLMesh itself. Each model keeps its own license (Gemma, Llama, Apache-2.0 and others), and each model card records it.
