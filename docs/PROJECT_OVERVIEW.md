# SLMesh core: project overview (end to end)

What SLMesh is, what has been built and tested, what we learned, and what comes next. Last updated 2026-11-22.
Details live in three other files: the full experiment log [`research/PLAN.md`](../research/PLAN.md), the short research plan
[`research/RESEARCH_PLAN.md`](../research/RESEARCH_PLAN.md) and the tool plan [`TOOL_PLAN.md`](TOOL_PLAN.md).

---

## 1. The idea

**One endpoint, many small models.** SLMesh connects small specialist language models from any vendor behind one
OpenAI-compatible endpoint. A **router** (the planner) decides, for each message, which models to ask. Cheap models answer
easy messages and stronger models handle the hard ones.

**Two questions:**
1. Can a mesh of small specialists match one large model at a fraction of the cost?
2. Can the mesh keep improving from use (feedback and labels) **without getting worse**?

**The product goal:** a user plugs SLMesh in and it starts training itself from use. A user who prefers can instead train
it once from their own labelled file, with the same logic.

The first task throughout is **scam detection**: is a message a scam or not? It was later extended to a banking
"security vs other" view and a 77-intent view.

---

## 2. How the tool works

```
 user / app ──► POST /v1/chat/completions ──► Planner (router) ──► judge nodes ──► verdict ──► act / explain ──► answer
                                                   ▲                 (classifier → security → big model)
                                                   │
 user / app ──► POST /v1/feedback ──► reward ──────┘  (learned routers update)
                    │
                    └── label ──► label store ──► retrain (by hand or automatically) ──► guard check ──► new version or keep old
```

### 2.1 Parts

| Part | What it does | Where |
|---|---|---|
| Server | OpenAI-compatible endpoint (`slmesh up`), plus `/v1/feedback` for rewards and true labels | `slmesh/server.py` |
| Config | `mesh.yaml` lists backends, nodes, planner, cascade thresholds and learning; `slmesh.lock` pins versions | `slmesh/config.py` |
| Nodes | A node is a model plus an adapter (its prompt and output format) plus a backend | `slmesh/nodes/` |
| Model cards | Qwen3-0.6B, Qwen3-0.6B + our LoRA, Gemma-3-1B, FunctionGemma-270M, Foundation-Sec-8B, a big generalist, TF-IDF + LR | `slmesh/cards/` |
| Backends | Ollama, any OpenAI-compatible server, a simulator, and `tfidf-lr` (TF-IDF + logistic regression with numpy only) | `slmesh/backends/` |
| Routers | Rules cascade (ask the cheap classifier, move on when it is unsure); security-gated cascade; LinUCB learned router; post-classification router | `slmesh/planner/` |
| Guard | A fixed, trusted labelled set (at least 100 items) that is never trained on. A new version replaces the live one only if guard log-loss and each class's recall do not drop by more than the tolerance | `slmesh/learn/guard.py` |
| Online learning | Per-batch updates to a `tfidf-lr` model, checked by the guard, with snapshots and rollback | `slmesh/learn/tfidf_online.py` |
| Tuning | `slmesh tune mesh.yaml status / export / run / rollback`, with numbered versions and hashes pinned in `slmesh.lock` | `slmesh/learn/tune.py`, `slmesh/cli.py` |
| Trainers | `mlx-lora` (LoRA on Apple MLX, run in a subprocess), `peft-lora` (the same on CUDA, MPS or CPU; extra `peft`) and `tfidf-lr` (full retrain, needs scikit-learn) | `slmesh/learn/trainers/` |
| **Automatic retraining (new)** | `learn.tune.auto: true` retrains in the background once `min_new` new labels arrive; the guard decides; an accepted version is served at once | `slmesh/learn/auto.py` |
| Agent Lightning | Reward-based (RL) training of the router: agent class, task builders, `agl-rl` trainer wrapper with generated script and launcher. Server, controller and agent path smoke-tested on a Mac with agentlightning 1.0.3; verl training steps run on a Kaggle T4 with toy tasks, no improvement measured | `slmesh/learn/agl_router.py`, `agl_data.py`, `trainers/agl_rl.py` |

### 2.2 The models and who trains them
- **Trained by us:**
  - Qwen3-0.6B with LoRA adapters (one per task);
  - TF-IDF + logistic regression, which trains in seconds on a CPU.
- **Used as is:** the Security 8B model and the big generalist (the second and third stages of the cascade).
- **Never scored:** llama3.1:8b. It only writes the text of the synthetic data sets.

### 2.3 Rules the tool keeps
- **Dependencies:** the core needs only `pyyaml` + `numpy`, and HTTP uses the standard library. scikit-learn (`slmesh[train]`)
  and mlx are optional.
- **Separation:** the tool never imports `research/`.
- **Every learning path is guard-gated and versioned.** Rollback only changes which version is active.

### 2.4 Turning on self-training (S2)
```yaml
learn:
  labels: labels.jsonl          # every labelled feedback is appended here
  tune:
    node: classify              # a tfidf-lr node
    dir: tune                   # numbered versions + registry.json
    guard: guard.jsonl          # >= 100 trusted labelled messages
    min_new: 500                # retrain after this many new labels
    trainer: {type: tfidf-lr}   # pip install 'slmesh[train]'
    auto: true                  # off unless set
```

**Live check (2026-11-22):**
- Before any feedback, the untrained model called "dinner tonight with family" a scam.
- 20 labels were then sent through `/v1/feedback`.
- The server retrained in 1.5 s; the guard accepted it (log-loss 0.693 → 0.440) and the server switched to v1.
- The same message then came back benign, and `slmesh tune status` listed the run.

---

## 3. What the research found

**Rules for every experiment:**
- Each one is pre-registered in `research/PLAN.md` and committed before it runs.
- One run, with fixed success criteria; no re-runs or setting changes after seeing results.
- Follow-ups prompted by a result are disclosed as such.
- Every result is marked REAL or SYNTHETIC.
- Test data is never trained on or used to pick settings.

| Block | Data | Finding |
|---|---|---|
| A–E | Simulated, then early real runs | Small models' **stated confidence was nearly useless** for routing |
| F–G | REAL smishing SMS | **TF-IDF matched the 8B security model at about 1/80 of the cost.** A TF-IDF-first cascade was the best cheap setup (0.975 vs 0.942, small test) |
| H | REAL smishing | Per-batch online updates did not help; **full retraining did** |
| I–K | REAL smishing | **LoRA Qwen3-0.6B was the best single model**; no cascade beat it on this easy data set |
| L–L4 | SYNTHETIC software-asset-management (SAM) and finance | TF-IDF is weak on rule-like tasks. LoRA passed dev but not held-out families or drift. Guarded online learning recovered finance drift but not SAM; replay did not fix SAM |
| L5 | REAL Banking77 | Security view: LoRA macro-F1 on unseen intents 0.741 vs TF-IDF 0.685 (passes). 77-way: 0.884 vs 0.888 (within one standard error, so roughly tied) |
| L6 | REAL Banking77 security | **TF-IDF first, LoRA only when unsure: passes.** Test accuracy 0.994 vs LoRA 0.993, and only **2.6%** of messages reached LoRA. Unseen intents: 0.733 vs 0.741 (within the bar) |
| L7 | REAL Banking77 + simulated label noise | **Guarded retraining learns from correct labels** (0.689 → 0.949, equal to training on everything). With 20% wrong labels the guard let a worse version through in 2 of 5 orders |
| L8 | Same | A 1,000-item guard at the strictest tolerance never got worse, **but only by not learning** (0 of 140 updates accepted under noise) |
| L9 | Same | A paired-bootstrap acceptance rule was **no better than the current rule** (0.790 vs 0.798 under noise) and still made 1 bad acceptance in 20 orders |

**What it adds up to:**
1. **Cheap first, strong when needed works.** TF-IDF handles most messages and the stronger model is called rarely, for
   the same accuracy (blocks G and L6).
2. **Training a small model pays off where TF-IDF is weak**, for example on intents it has not seen (L5). On easy or
   word-driven tasks the two are tied.
3. **Self-training from trusted labels works. From noisy labels, guards help on average** (about +0.05 macro-F1) but none
   tested guarantees "never worse" (L7–L9). That is why automatic retraining is opt-in.

**Data:**
- smishing SMS data (real);
- Banking77 (real, CC BY 4.0; the security grouping is ours);
- synthetic SAM and finance sets (labels assigned by rules, **not yet hand-checked**).

---

## 4. Timeline

| Date | Milestone |
|---|---|
| 2026-11-02 | v0.1: runtime, adapters, routers, simulator, experiment harness |
| 2026-11-04 to 11-10 | Real-model skill measurements; Ollama backend; smishing blocks F–G |
| 2026-11-18 | MLX LoRA trainer and `slmesh tune` |
| 2026-11-20 to 11-21 | Synthetic SAM and finance sets (L–L4); Banking77 LoRA (L5); tool and research plans |
| 2026-11-21 to 11-22 | L6 to L9 run and recorded; S2 automatic retraining built, tested and checked live |

63 commits on `main`. None are pushed yet.

---

## 5. Current status

| Area | State |
|---|---|
| Tests | 105 passed, 1 skipped (`pytest -q`) |
| Tool | Runs end to end: serving, routing, feedback, manual tuning, opt-in self-training for TF-IDF |
| Research | Blocks A to L9 complete and written up |
| Known limits | **Binary verdicts only** in the mesh. **LoRA:** serving a trained adapter is manual, and automatic retraining does not cover LoRA. **Agent Lightning** has run training steps on toy tasks with no measured improvement, and the experiment that would justify it (block M2 stage 2) has not run. **Synthetic labels** are not hand-checked |
| Environment | The repo is in iCloud, and with the disk nearly full files get moved off the Mac and `.venv` reads hang. Recent runs used `/opt/homebrew/bin/python3.11` (same library versions) |

---

## 6. Next steps

### Tool (in order)
| # | Step | Why now |
|---|---|---|
| S3 | `slmesh tune` from a user's labelled file (import and train once) | The "train it once" half of the product goal |
| T2 | Document the TF-IDF-first cascade as the recommended cheap setup | L6 passed |
| T3 | Threshold helper: pick the cascade threshold from cross-validated TF-IDF confidences | L6 picked t = 0.81 this way |
| S1 | Cold-start defaults: a pre-trained `tfidf-lr` and a guard set per task, so a new install works on day one | Needed for plug-and-play |
| T6 | LoRA serving helper (fuse the adapter, import into Ollama) inside `slmesh tune` | Lets LoRA versions be served without manual steps |
| T4 | Multi-class verdicts through nodes, cascade and guard | On hold: L5 found LoRA tied with TF-IDF on 77 intents |
| T7 / S5 | Agent Lightning: reward-based training of the router, learning from implicit signals | Implemented 2026-11-25 (agent, task builders, `agl-rl` wrapper); smoke-tested 2026-11-26 without a GPU (agent, server, controller, rewards); verl training steps run 2026-11-29 on a Kaggle T4, no improvement measured; the Tuner has no router mode, so a trained router is not yet checked by the RewardGuard or served |

### Research (in order)
1. **Multi-seed check** of the main LoRA results; all are one seed so far.
2. **SAM drift:** scheduled guarded full retraining, which blocks H and L7 point to.
3. **A real big model** for the escalation stage.
4. **E5:** an RL router through Agent Lightning. Research stopped after stages 0 and 1 of block M2 (stage 2 not run); the integration is implemented and has not produced a trained router.
5. **Guard design** is closed for now (L9). Reopen only with a new idea.

### For you
- Hand-label `research/synth/review_100.csv`. Until then, synthetic results stay provisional.
- Rotate the API key from the separate `tca-compiler` project, if not already done.
- Push the commits when you are ready.
- Free some disk space so iCloud stops moving project files off the Mac.

---

## 7. Review plan

| What to review | How | Status |
|---|---|---|
| S2 code (`learn/auto.py`, `learn/trainers/tfidf_full.py`, config wiring) | Read for thread-safety, the version swap, and failure handling | To do |
| S2 behaviour | Live `slmesh up` check | **Done**, passed (section 2.4) |
| L6–L9 write-ups | Read `research/PLAN.md` blocks L6–L9 against `research/results/*.json` | You |
| README self-training section | Check that it states the limit clearly | You |
| Tests | `pytest -q` | Passing |
