# SLMesh core

> **Where things live.** The mesh study (Phases 1 to 3: routing, cascades, guarded retraining; blocks L1 to L18, M1, M2, P2, P3, S1 to S5) is a
> frozen record in the repository `slmesh-mesh-study`, at tag `mesh-phase3-final`. This repository continues as the detection service for
> SLMesh Guard (`POST /v1/guard/check`, the DeBERTa detector, `slmesh adapt`). Mesh code stays here for now; the guard service itself uses
> only `slmesh/guardcheck/` (self-contained), and `slmesh adapt` imports one mesh module (`slmesh.learn.tune.NearDup`).

**Connect specialist small language models from any vendor into one network. Run it locally, and let it learn from use.**

> Status: pre-alpha (v0.1.0.dev0). The runtime, adapters, rule and bandit routers, server, simulator and experiment harness work and are tested. Real-model runs are not yet verified end-to-end, and the Agent Lightning integration is written but has never been run against Agent Lightning (see Learning below).

SLMesh core connects small models (Google's FunctionGemma, Cisco's security models, Qwen, Phi, Gemma and others) so they work as **one system** behind a single OpenAI-compatible endpoint. A planner splits each task, routes every step to the right specialist, and escalates to a large model only when it has to.

*MCP connects models to tools. SLMesh connects models to each other.*

The Python package and the command are both called `slmesh`. [SLMesh Guard](https://github.com/vsingh45/slmesh-guard), a security gateway for AI agents, is a separate project designed to run on top of this one.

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

**Optional second check.** The TF-IDF router is fast but goes by words it has seen. To have a model look again at every request it
would leave on the general model, add this under `auto:` in `mesh.yaml`:

```yaml
  second_check:
    node: general                  # which model is asked
    about:
      security: "cybersecurity: attacks, scams, phishing, malware, vulnerabilities, hacked accounts, passwords"
      general: "ordinary banking, cooking, coding or travel questions"   # optional
```

A request TF-IDF gives to a specialist goes there directly. Any other is shown to that model, which may still send it to a
specialist; this adds one short model call (about 0.2 s with a 7B model on an Apple silicon laptop). The guard check judges the
TF-IDF router only.

Limits: it needs domain labels; it checks routing only, not whether a specialist answers better than the general model; it has only
been tested on Apple silicon with stub models and synthetic rows, not against real model servers in this mode and not on real finance
or health data. Details: [`docs/auto.md`](docs/auto.md).

An **experimental advanced mode** (`slmesh auto advanced.yaml --data examples.jsonl`: bake-off, LoRA and an LLM router) is described
in the same document.

## Step-by-step guide

Pick what you need:

| You want to | Use | Needs |
|---|---|---|
| Send each request to the right model | the [quickstart](#quickstart-one-command) above | CPU for the router, plus your model servers |
| Give each text a label (intent, category, ...) | A. Label mesh | CPU and one local LLM |
| Fine-tune a small model with LoRA (scam / benign) | B. LoRA fine-tuning | Apple silicon, or any machine with PyTorch |

### Install

You need Python 3.10 or newer, [Ollama](https://ollama.com) (or another OpenAI-compatible model server) and git.

```bash
git clone https://github.com/vsingh45/slmesh-core && cd slmesh-core
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[train]"
```

Check that everything works without downloading any model:

```bash
slmesh run examples/banking-security/mesh.yaml "my card was stolen"
```

### A. Label mesh: your own labels, no GPU

A fast TF-IDF model answers when it is sure; otherwise a local LLM is asked.

**1. Prepare your examples.** One JSON object per line, in `mymesh/data/examples.jsonl`:

```json
{"text": "my card was charged twice", "label": "double_charge"}
{"text": "how do I change my PIN?", "label": "change_pin"}
```

200 of them are held out for checking (100 to choose the threshold, 100 as the guard), so give a good deal more than that,
with many per label. Accuracy is poor with only a few examples per label.

**2. Copy the template** and get the model it uses (about 4.7 GB):

```bash
mkdir -p mymesh/data
cp examples/finance/mesh.yaml mymesh/mesh.yaml
ollama pull qwen2.5:7b-instruct
```

To use another model, change `model:` under `nodes.strong` in `mymesh/mesh.yaml`.

**3. Train and deploy.** This trains the TF-IDF model, asks both models about the held-out examples, chooses when to ask the LLM,
and deploys version 1:

```bash
slmesh auto mymesh/mesh.yaml --data mymesh/data/examples.jsonl --no-serve
```

**4. Try it, then serve it** (OpenAI-compatible, on port 8700):

```bash
slmesh run mymesh/mesh.yaml "I was billed two times"
```

```bash
slmesh up mymesh/mesh.yaml
```

**5. Retrain** by adding rows to `examples.jsonl` and running step 3 again. The new version goes live only if it does at least as
well on the guard. To go back: `slmesh rollback mymesh/mesh.yaml 1`.

This mode does not yet learn from feedback sent to the running server. Settings, including defences against bad labels:
[`docs/auto.md`](docs/auto.md).

### B. LoRA fine-tuning (scam / benign)

This trains LoRA adapters for a small model (Qwen3-0.6B) on your machine. You do not need anyone else's adapter files.
`slmesh tune` currently handles two classes only, `scam` and `benign` (you can map your own names onto them).

**1. Make a separate environment for training**, so the large ML libraries stay out of the tool's own.

Apple silicon:

```bash
python3 -m venv ~/slmesh-train && ~/slmesh-train/bin/pip install mlx-lm
```

Linux, Windows or NVIDIA (see [`docs/peft-lora.md`](docs/peft-lora.md); not tested on NVIDIA, AMD or Windows):

```bash
python3 -m venv ~/slmesh-train && ~/slmesh-train/bin/pip install -e ".[peft]"
```

**2. Write `mylora/mesh.yaml`:**

```yaml
name: my-judge
backends:
  ollama: { type: ollama, base_url: "http://localhost:11434" }
nodes:
  classify: { model: "qwen3:0.6b", backend: ollama, adapter: classifier, card: qwen3-0.6b }
planner: rules
learn:
  labels: labels.jsonl          # imported labels are kept here
  tune:
    node: classify
    dir: tune                   # trained versions are saved here
    guard: guard.jsonl          # at least 100 trusted examples of both classes, never trained on
    trainer:
      type: mlx-lora                       # on Linux / Windows: peft-lora
      model: mlx-community/Qwen3-0.6B-bf16 # on Linux / Windows: Qwen/Qwen3-0.6B
      python: /Users/you/slmesh-train/bin/python   # full path to the training environment's python
```

**3. Write `mylora/guard.jsonl`**, with lines like these:

```json
{"text": "You won a prize, click here to claim it", "label": "scam"}
{"text": "Are we still on for lunch?", "label": "benign"}
```

**4. Download the base model** (about 1.2 GB; it shows the size and asks first):

```bash
slmesh models pull hf:mlx-community/Qwen3-0.6B-bf16 --python ~/slmesh-train/bin/python
```

(On Linux or Windows use `hf:Qwen/Qwen3-0.6B`.)

**5. Import your training data** (CSV or JSONL):

```bash
slmesh tune mylora/mesh.yaml import my_labels.csv --text-field text --label-field label
```

If your labels have other names, add for example `--map spam=scam,ham=benign`.

**6. Train.** The new adapter is accepted only if it passes the guard:

```bash
slmesh tune mylora/mesh.yaml run
```

By default this waits for 50 new labels; add `--force` to train with fewer.

**7. Check, serve or go back:**

```bash
slmesh tune mylora/mesh.yaml status
```

```bash
slmesh tune mylora/mesh.yaml serve
```

`serve` merges the adapter into the base model and imports it into Ollama. Put the model name it prints into `model:` of the
`classify` node, then run `slmesh up mylora/mesh.yaml`. To return to an earlier version: `slmesh tune mylora/mesh.yaml rollback 1`.

### If something fails

```bash
slmesh doctor mymesh/mesh.yaml
```

It checks that each model server answers and has its model, that the training base model is present, and that there is disk space.

## Other ways in

Fastest start, no models to download: [`examples/banking-security/`](examples/banking-security/) is a pre-trained
TF-IDF mesh that runs with numpy only (`slmesh run examples/banking-security/mesh.yaml "my card was stolen"`).

```bash
git clone https://github.com/vsingh45/slmesh-core && cd slmesh-core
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

## Reproducing the SLMesh Guard paper

The detector's training, scoring and offline checks are in [`research/guard/`](research/guard/). The gateway and its
end-to-end tests are in [SLMesh Guard](https://github.com/vsingh45/slmesh-guard). Every experiment has a plan committed
before its scored run (`*_PREREG.md`) and a results file (`*_FACTS.md`); the numbers are in `research/guard/results/`.

```bash
pip install -e ".[dev,train]"
python -m pytest tests -q                              # no network or weights needed
python research/guard/fetch.py                         # the public data sets, at pinned revisions (about 10 MB)
python research/guard/train.py --out <folder outside the repo>          # train a detector, or:
python research/guard/weights.py download <owner/name> <folder> --revision <sha>   # the scored weights
python research/guard/weights.py verify <folder>       # compare with model-files.sha256
```

| Part of the paper | Plan | Results | Script |
|---|---|---|---|
| Outside test sets and public baselines | `OUTSIDE_PREREG.md` | `OUTSIDE_FACTS.md` | `outside_score.py` |
| Training seeds | `SEEDS_PREREG.md` | `SEEDS_FACTS.md` | `run_seeds.sh`, `seed_stats.py` |
| Tool calls by seed, InjecAgent | `SEEDS_TOOLCALLS_PREREG.md`, `INJECAGENT_PREREG.md` | `SHORT_CHECKS_FACTS.md` | `short_checks.py` |
| Matched clean tool outputs | `CLEAN_OUTPUTS_PREREG.md` | `CLEAN_OUTPUTS_FACTS.md` | `clean_outputs.py` |
| Live agent run (AgentDojo) | `LIVE_AGENT_PREREG.md` | `LIVE_AGENT_FACTS.md` | `live_agent.py`, `live_stats.py` |
| Live run with the gateway's parts apart | `LIVE_COMPONENTS_PREREG.md` | `LIVE_COMPONENTS_FACTS.md` | `live_components.py`, `live_components_stats.py` |

All paths in the table are under `research/guard/`. The other plans there name their own scripts. Each script's first
lines give its commands.

Limits: the weights and the text of the test rows are not in the repository; manifests with hashes are. The scripts keep
their working files under `~/slmesh-work`. The live runs need the SLMesh Guard gateway, Ollama with the agent model and
AgentDojo 0.1.35, and took about 12 hours per arm on one laptop. Results can differ slightly on other hardware.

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

### Data credits

- **SMS phishing data** (`research/data/smishing_mishra_soni/`, and the `research/data/smishing_*.jsonl` files made from
  it): S. Mishra and D. Soni, "SMS Phishing Dataset for Machine Learning and Pattern Recognition", Mendeley Data, version 1,
  2022, doi:[10.17632/f45bkkt8pr.1](https://doi.org/10.17632/f45bkkt8pr.1), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made here: label spelling made uniform, 22 duplicate
  texts removed, the `spam` class left out, and the rows split into train and test files. Details:
  [`research/data/smishing_mishra_soni/README.md`](research/data/smishing_mishra_soni/README.md).
- **Banking77** (`research/data/banking77/`): CC BY 4.0; the licence text is in `research/data/banking77/raw/LICENSE_gh.txt`.
- The prompt-injection data sets are not in the repository; `research/guard/fetch.py` downloads them and
  `research/guard/data.py` lists each one's licence.
