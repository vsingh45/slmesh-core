# `slmesh auto`

Two modes. The **simple mode** sends each request to a specialist model or to a general model, using TF-IDF + logistic regression.
The **advanced mode** (experimental) also bakes off and trains models and an LLM router.

## Simple mode

```bash
pip install -e ".[train]"        # adds scikit-learn
slmesh auto examples.csv --general qwen2.5:7b-instruct \
    --specialist finance=<model> --specialist health=<model>
```

`<model>` is one of:

| write | meaning |
|---|---|
| `NAME` or `ollama:NAME` | a model in Ollama on this machine (`http://localhost:11434`) |
| `openai:MODEL@http://host:port/v1` | a model on an OpenAI-compatible server that you run (llama-server, vLLM, LM Studio, ...). `/v1` is added if the address has no path |
| `llama-cpp:MODEL`, `mlx:MODEL`, `vllm:MODEL`, `sglang:MODEL` | the same, on that engine's default port; `@URL` overrides it |

For a server that needs a key, add `api_key_env: NAME_OF_VARIABLE` to its backend in the generated `mesh.yaml`.

Options: `--no-serve` stops after deploying.

### The examples file

CSV with a header line `text,domain` (put quotes around a text that contains commas), or JSONL with `{"text": ..., "domain": ...}` per
line. No answers are needed. `domain` is one of your specialists, or `general` for a request no specialist should get. Domains are not
case sensitive. A repeated text counts once; if its domains differ, the last one is used and you are told.

How many:

- at least 200 different examples in all, so that the guard set has 30 items;
- at least 20 *training* examples for `general` and for every specialist (about 60% of the examples become training examples, so about
  35 per domain);
- below about 100 training examples per domain you get a warning;
- the 2% limit below allows **no wrong pick at all** until the guard set has 50 `general` items (about 330 `general` examples).

### What the command does

1. Writes `mesh.yaml` next to the examples. It never overwrites a `mesh.yaml` that you edited or that it did not write. If you edit it
   and repeat the same command, your file is used; if you also change the models on the command line, it stops and says so.
2. Checks everything first and lists every problem together: bad data lines, domains without a model, too few examples, scikit-learn
   missing, Ollama or another server not answering. A server that is up but lists other models only gets a note. A model that Ollama
   does not have is downloaded with `ollama pull`; above 2 GB in total, or if the size cannot be found, it asks first.
3. Splits into train / dev / guard / test with a fixed seed, every domain in about its overall share. Training and dev lose texts that
   are near-duplicates of guard or test texts.
4. Trains one TF-IDF "is this request for this specialist?" model per specialist. A specialist gets a request only if its model gives
   at least 0.5 (higher if needed to take at most 1% of other dev requests); if several do, the highest wins; otherwise `general`.
5. Guard check. A new router goes live only if it sends **more guard requests to the right model** than the live one (the first time:
   than sending everything to `general`) **and** its wrong picks of a specialist are at most 2% of the number of `general` guard items.
   A pick of the wrong specialist counts too.
6. Deploys a numbered version (`.slmesh/registry.json`, `decisions.jsonl`, `slmesh.lock`) and prints a report: per domain how many
   test requests reached the right model, how many `general` ones went to a specialist, confusions between specialists, warnings.
7. Serves `http://127.0.0.1:8700/v1` (OpenAI-compatible). Only the last user message of a request is sent to the chosen model. If a
   specialist does not answer, the general model is asked.

If the first router fails the guard, nothing is deployed and the command exits with an error; correct the data and run it again.

### Later

```bash
slmesh up mesh.yaml [--port 8700]             # serve the deployed version, and collect feedback
slmesh auto mesh.yaml                         # the same on port 8700, after checking the models
slmesh auto examples.csv                      # retrain from the (grown) file, with the existing mesh.yaml, then serve
slmesh run mesh.yaml "my card was stolen"     # one request through the deployed version
slmesh rollback mesh.yaml 1                   # go back to version 1; restart the server
```

Once something is deployed the split is kept: guard and test items never move into training, new rows go to training, and a new
specialist's examples also add to guard and test. A changed domain label reaches training rows but not guard or test rows. Rows removed
from your file stay in the saved split. To split again, delete `.slmesh/split.json`.

### Skill files

Plain-text instructions for one model, sent as its system message with every request routed to it. It works with any model server,
including one that serves a model you fine-tuned yourself.

```bash
slmesh auto examples.csv --general qwen2.5:7b-instruct \
    --specialist finance=openai:our-finance-model@http://localhost:8000/v1 \
    --skill finance=skills/finance.md
```

Or add `skill: skills/finance.md` (relative to `mesh.yaml`) to a node in `mesh.yaml`. A `---` header block, as in `SKILL.md` files, is
removed. The file is read when the server starts: restart after editing it. `slmesh rollback` goes back to an earlier router, not to
earlier skill text; `slmesh.lock` records a fingerprint of the text at deployment. It is instructions only: no script is run and no
other file is read. Every request carries the whole file, so keep it short. A model whose chat template has no system role may refuse
or ignore it. It does not change routing. Whether it improves answers is for you to measure.

### Feedback

```bash
curl -s localhost:8700/v1/feedback -d '{"request_id": "<slmesh.request_id of the reply>", "domain": "finance"}'
```

`domain` is where the request belonged. Rows are kept in `.slmesh/feedback.jsonl`; after every 50 new ones (`auto.min_new`) the router
is retrained in the background, with the same guard, and the server switches only if the new one is accepted. About 30% of the feedback
texts are kept for the guard set and never train a router; the rest train. Which side a text falls on depends on the text alone.
Feedback never enters the test set. Request ids are only known to the server process that answered them. After a rollback, the next batch is trained from
all collected feedback again; remove bad rows from the file first.

### Limits

- **You need domain labels.** Nothing is labelled for you.
- **It checks routing only**, not whether a specialist answers better than the general model. Measure that yourself.
- **A new router must beat the live one on the guard set**, which is your held-out examples plus the part of the feedback kept for it.
  A few feedback rows may put none, or too few, there to show a gain; it is judged again at the next batch.
- Feedback is mostly corrections, so the guard rows from it lean towards what the live router got wrong. The held-out examples stay in
  the guard set, and the 2% limit on wrong picks still applies.
- A small guard set gives a rough verdict; the report says how big it is.
- TF-IDF sees words, not meaning: wording unlike the examples tends to stay on the general model, and mistakes are possible.
- **Put everyday requests in the `general` examples.** The router only knows the kinds of `general` text it has seen. In block L18
  (research/PLAN.md), the advanced mode's TF-IDF router, with a threshold of 0.02, sent 96% of ordinary SMS messages and 81% of casual
  instructions to the security model; neither kind was in its examples. Simple mode never goes below 0.5. Tried afterwards on the same
  items (exploratory, not a registered test), it sent 600/600 security requests to the specialist and 5/1,200 others.
- Saved versions hold absolute paths; after moving the folder, delete `.slmesh` and run again.
- **What has been tested:** on one Apple silicon Mac, with synthetic finance / health / general rows and stub models in place of every
  model server (`tests/test_routing.py`; the TF-IDF routers are really trained). Simple mode has **not** been run against a real Ollama
  or OpenAI-compatible server, on Linux or Windows, or on real finance or health data.

## Advanced mode (experimental)

```bash
slmesh auto advanced.yaml --data examples.jsonl
```

For a mesh file you write yourself. Overrides: `--no-serve`, `--router-model`, `--trainer mlx-lora|peft-lora|agl-rl|apo|none`. After the
first run, `slmesh auto advanced.yaml` (no `--data`) serves what is deployed and keeps learning; `slmesh up` serves the deployed version
without batch rounds; `slmesh rollback advanced.yaml N` goes back to version N. Keep it in another folder than a simple-mode mesh: both
use `.slmesh` and `slmesh.lock`.

### Examples file

One JSON object per line: `text`, `answer` (or `label`), and optionally `domain` (which specialist the request belongs to; default
`general`), `metric` (`label` default, `letter`, `cwe`, `exact`). At least 667 examples, so the guard set has 100.

### mesh.yaml

Nodes as usual. Use `adapter: answer` for a general model on tasks that are not scam verdicts. Optional:

```yaml
router: { model: Qwen/Qwen3-0.6B }   # the only router model that ships, is tested and is documented
auto:
  specialists: { security: security } # node -> domain; default: nodes with a security adapter
  latency_ms: 1500                    # router decision budget (p95)
  min_new: 200                        # new answered requests before a batch round
  python: /path/to/python             # an interpreter with the training libraries
  node_base: <HF or MLX id>           # training weights of the small node, if it is not qwen3:0.6b
```

### Steps

1. Hardware and disk. 2. Missing models; asks first if more than 2 GB. 3. Split train / dev / guard / test with a fixed seed, kept in
`.slmesh/split.json`. 4. Bake-off: every node once, cached. 5. Nodes: a tfidf-lr node (scam/benign data only, since that format is
binary), a LoRA on the small node (not on CPU-only machines). 6. Router. 7. Guard. 8. Deploy: `.slmesh/registry.json`,
`decisions.jsonl`, `slmesh.lock`. 9. Serve and learn. 10. Summary.

### Routing

1. If a tfidf-lr node is at least `keep_conf` sure (picked on dev: right at least 99% of the time), its answer stands.
2. Otherwise the live router names one node: the learned Qwen3-0.6B router (thinking off; a reply that is not exactly one node name goes
   to the fallback), the skill-table bandit, or the fallback (TF-IDF topic model plus first-pass confidence threshold).

The best route in the training data is the cheapest node that was right, else the strongest node. Reward: correct minus 0.3 x cost/40.
A candidate router goes live only if its guard reward is higher than the live one's, it sends at most 2% of off-task guard items to a
specialist, and its p95 decision time is within the budget.

### Trainers by hardware, and how far each has run

| machine | nodes | router | verified |
|---|---|---|---|
| Apple silicon | mlx-lora | mlx-lora, served through Ollama | run end to end on real data and models (block L18): NOT SHOWN, the trained router sent 1.7% of security requests to the specialist |
| Linux + NVIDIA | peft-lora | peft-lora, then Agent Lightning + verl GRPO | not run end to end; verl output is used only if it leaves a merged model in `.slmesh/run*/agl/merged` |
| CPU only | skipped | Agent Lightning APO on the router prompt + bandit | APO needs `agentlightning[apo]==0.3.0` in `auto.python` (Agent Lightning 1.0 has no APO); ran once against a fake OpenAI server on a Mac (2026-12-05, SIMULATED), never on real models |

If the router cannot meet the misroute limit with Qwen3-0.6B, the next model to try is Qwen3-1.7B (same family).

### CWE definitions for CVE-to-CWE requests (optional)

A node with `adapter: security_cwe` normally gets the request as it is. Give it `cwe_examples: <file.jsonl>` (rows `{"description": ..., "cwe": "CWE-79"}`,
official labels; never rows you will test on) and the request becomes: the CVE text, the ten most likely CWEs each with its official MITRE definition,
and an instruction to choose the most specific one. The shortlist is plain numpy (`slmesh/cwe.py`); without labelled CVEs it is weak, so examples are required.

Measured (block P2-CWE in `research/PLAN.md`, registered before the run): Cisco Foundation-sec 1.1 8B on 400 unused 2026 CVEs, 48.3% plain, 62.8% with
definitions, gain +14.5 points (95% interval +10.0 to +19.0). That test used a scikit-learn logistic-regression shortlist. The numpy shortlist shipped here was then
tested on 400 further new CVEs (block P2-CWE2): Cisco 48.3% plain, 58.8% with the shipped prompt, gain +10.5 points (+6.0 to +15.0). With the same prompt Qwen2.5-7B
got 54.5%; the difference to Cisco (+4.3 points, 0.0 to +8.8) is too uncertain to say the specialist is better.

### NVD lookup (optional)

For requests that name a CVE, a node can be given the official CWE from the National Vulnerability Database as a short note before
the model answers. It is off unless the node says so, and offline unless the mesh file says so:

```yaml
lookup:
  nvd: { online: true, cache: .slmesh/nvd, ttl_days: 7 }   # without online: true only the local cache is read
nodes:
  sec: { model: ..., backend: ..., adapter: answer, lookup: nvd }
```

- Only the CVE id leaves the machine, sent to `services.nvd.nist.gov`. A failed or slow lookup is skipped.
- Only CWE ids (`CWE-<number>`) from the reply are shown to the model, inside fixed wording that calls them data, not instructions.
- It helps only when the request contains the CVE id. A description without an id is not looked up. Whether the note raises answer
  quality has not been measured (Phase 2); published labels for test items would leak the answer, so never use it on test items.
- Without an NVD API key, calls are spaced 6.5 seconds apart.

## Safety settings in a mesh file

- `mask: true` replaces e-mail addresses, card, account, IBAN, social security and phone numbers, and names that follow a cue, with placeholders before any node,
  log or label file sees a request. It is pattern based (`slmesh/masking.py`) and **not anonymisation**: names without a cue, addresses and details written in words pass through.
  It does not touch the example files you supply.
- `slmesh lock mesh.yaml` pins file hashes; `up`, `run` and `auto mesh.yaml` then refuse to start if a pinned file changed, vanished or a new one appeared. List model files under
  a node's `weights:`. Not covered: weights inside Ollama or another server, weights already in memory, or someone who can rewrite `slmesh.lock`. `require_lock: true` refuses to start without one.
- Every logged request has a `shape`: `route`, `cascade` or `cooperate`.

## Task mode: a label mesh (`auto: {mode: task}`)

`slmesh auto mesh.yaml --data examples.jsonl` with rows `{"text": ..., "label": ...}`. It holds out a guard and a dev set, trains the cheap `tfidf-multi` node on the rest,
asks both nodes about dev and guard, chooses the cascade threshold on dev (reward = correct - cost_weight * cost share), and deploys a numbered version unless its guard reward is
below the live one. `up`, `run`, `rollback` and the lock check work on it. Needs scikit-learn. Not yet in this mode: learning from served feedback. Templates:
`examples/finance`, `examples/health`, `examples/security` (build their data first with `research/phase3/build_templates.py`).
