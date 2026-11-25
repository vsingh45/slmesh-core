# Agent Lightning 1.0: training the router (implemented, never run)

**Status.** Written from Agent Lightning's documentation and its `calc_x` example, tested against a stub of its endpoints. It has never been run
against Agent Lightning, verl or a GPU. Training needs a Linux machine with an NVIDIA GPU (Agent Lightning's own requirement); this repository's tests
run on a laptop. The research experiment this was meant for (block M2 stage 2) has not run, and the earlier stages found no reason to expect it to
win; see `research/PLAN.md`.

## What exists

| Piece | File | What it does |
|---|---|---|
| Agent | `slmesh/learn/agl_router.py` | `RouterAgent`, the class Agent Lightning's local runner imports. One rollout = one message: it asks the policy model (through the per-rollout proxy URL `AGL_OPENAI_BASE_URL`) to answer `small` or `big`, looks up the reward and posts it once to `AGL_EVENT_URL` with the Bearer key, as `calc_x` does. |
| Tasks | `slmesh/learn/agl_data.py` | `table_tasks` (every route's reward known: full information) and `replay_tasks` (one logged route, for inverse-propensity rewards), as `{"input": {...}}` rows. |
| Trainer | `slmesh/learn/trainers/agl_rl.py` | `agl-rl`: writes train/val task files, `overrides.json` (the config merged over Agent Lightning's base config), `train_router.py` and `run_local.sh`. `train()` runs the launcher only on Linux with an NVIDIA GPU. |
| Scaffold | `slmesh/learn/agent_lightning.py` | `report_reward` now really posts the reward, only inside a process Agent Lightning started. |

Reward rules the agent follows (and why):
- It posts exactly one reward, and `run()` returns nothing, because returning one as well risks the trainer counting it twice.
- An unparsable reply gets `INVALID_REWARD` (default -1.0), posted like any other. A missing reward would be filled with 0.0 by the trainer.
- `ips` mode gives a route that differs from the logged one an explicit 0.0, never "no reward". There is no "matched" mode for this reason.
- If the model call fails, the rollout fails and no reward is invented.

## Using it on a GPU machine

1. Install Agent Lightning 1.0 and verl by its installation guide (`uv sync`, then `scripts/setup_verl.sh`; CUDA 12.9 or 13.0), and this package.
2. On any machine, build tasks and generate the folder:

```python
import json
from slmesh.learn.agl_data import table_tasks
from slmesh.learn.trainers.agl_rl import AglRlTrainer

rows = [json.loads(l) for l in open("table.jsonl")]       # {"text", "label", "routes": {"small": {"verdict", "cost"}, "big": {...}}}
AglRlTrainer({"model": "Qwen/Qwen3-0.6B", "group_size": 8}).prepare(table_tasks(rows), "agl-run")
```

3. Copy `agl-run/` to the GPU machine and run `bash run_local.sh`. It starts Ray, `agl-server`, `agl-controller` and the training script.
4. **First run is a smoke test.** A few steps only, looking at nothing but: does training start, does the agent's reward post arrive, does the reward vary.
   Do not read a result from it.

## What is unverified (all of it needs the GPU machine)

- That the config keys are what Agent Lightning's base config expects with verl 0.7.1 or 0.8.0 (the layout follows `calc_x`; I removed its tool-calling keys).
- That the task fields arrive as strings through `env_map` (the agent parses them from strings).
- That `AGL_OPENAI_BASE_URL` ends where the agent's `/chat/completions` call expects, and that model name `auto` works (as in `calc_x`).
- LoRA: `lora_rank` adds `lora_rank`, `lora_alpha` and `target_modules` to the model config from memory of verl's options. Not checked. The documentation
  of Agent Lightning is silent on LoRA; without it the 0.6B model is trained in full.
- That a multi-token thinking reply from Qwen3 fits `max_response_length` (128 by default); the agent scores the last route word after any thinking block.

## What is not built

- The Tuner has no router mode, so a trained router is not yet checked by a `RewardGuard`, versioned, rolled back, pinned in `slmesh.lock`, or served.
- No router-serving planner (an LLM-backed `learned-llm` planner).
- No run, anywhere. `make_scorer` raises `NotImplementedError` on purpose.
