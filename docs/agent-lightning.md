# Agent Lightning 1.0: training the router (implemented; the training loop runs on a GPU with toy tasks; no result)

**Status.** Written from Agent Lightning's documentation and its `calc_x` example. On 2026-11-29 three verl training steps ran end to end on a Kaggle T4
with toy tasks, with real rewards and a non-zero gradient in two of them (see the last section). That shows the loop runs, not that the router learns
anything useful. No RL result exists. Training needs a Linux machine with an NVIDIA GPU (Agent Lightning's own requirement); this repository's tests
run on a laptop. The research experiment this was meant for (block M2 stage 2) has not run, and the earlier stages found no reason to expect it to
win; see `research/PLAN.md`.

## What exists

| Piece | File | What it does |
|---|---|---|
| Agent | `slmesh/learn/agl_router.py` | `RouterAgent`, the class Agent Lightning's local runner imports. One rollout = one message: it asks the policy model (through the per-rollout proxy URL `AGL_OPENAI_BASE_URL`) to answer `small` or `big`, looks up the reward and posts it once to `AGL_EVENT_URL` with the Bearer key, as `calc_x` does. |
| Tasks | `slmesh/learn/agl_data.py` | `table_tasks` (every route's reward known: full information) and `replay_tasks` (one logged route, for inverse-propensity rewards), as flat rows. |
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

## What was tested

On 2026-11-26, on a Mac with no GPU, with `agentlightning` 1.0.3 from PyPI (it needs Python 3.12 or newer; pip hides it on older Pythons and offers
0.3.0, a different API), `scripts/agl_smoke.py` ran a real `agl-server` (with its LLM proxy), a real `agl-controller` (local runner), a stub model, and two
rollouts of `RouterAgent` started by the controller from `config.local.agent_class` and `env_map`. Both rollouts succeeded, the proxy recorded each model
request, and each reward event matched the task table (0.9925 and 0.85). That confirms: the `AGL_KEY`, `AGL_OPENAI_BASE_URL` and `AGL_EVENT_URL`
variables; the task fields arriving as strings through `env_map`; the reward POST shape; the `agl-server` and `agl-controller` keys that `run_local.sh`
uses. On Python 3.14.7 hydra 1.3.2 fails on its own help string; `scripts/agl_launch.py` skips that check (not needed on 3.12 or 3.13).
It does not cover the verl trainer, ray, torch, a GPU, or a real model.

On 2026-11-26 the same package was also tried on a free Kaggle notebook (2 x Tesla T4, Python 3.13). The task files loaded and Ray connected, but training
stopped at `from verl.trainer.main_ppo import TaskRunner`: I had installed verl 0.9.1 unpinned, and Agent Lightning 1.0.3 supports only verl 0.7.1 (with
vllm 0.12.0) or 0.8.0 (with vllm 0.22.0); its `scripts/setup_verl.sh <0.7.1|0.8.0> <cu129|cu130>` installs the right set and builds flash-attn 2.8.3 for
GPU architectures 8.0 and up. A T4 is architecture 7.5 and has no bf16, so that stack is not expected to run on Kaggle's T4 or P100; the kit's setup script
does not pin verl and should not be rerun there as it is. The verl step needs an Ampere or newer GPU (A100, L40S, RTX 3090 or 4090 and up).

A second Kaggle session the same day pinned the supported stack by hand (verl 0.7.1, vllm 0.12.0, transformers 4.56.2, agentlightning 1.0.3 installed
afterwards with `--no-deps`, since the resolver otherwise picked 0.3.0) and removed Kaggle's preinstalled jax, which broke `transformers` against the older
numpy. With `use_remove_padding=False`, sdpa attention, fp16, `gpu_memory_utilization=0.7` and `max_model_len=1024`, training got as far as loading the
model, the task files, Ray, agl-server and agl-controller, then stopped when vLLM's engine tried to compile a kernel (`ninja: build stopped`), which
needs a CUDA toolkit that Kaggle's image does not provide. No training step ran and no reward came from a real training run. What this shows: the
integration's setup is sound up to the vLLM engine; the install needs these exact pins and a machine with the CUDA toolkit and an Ampere or newer GPU.

## What is unverified (needs the GPU machine)

- That the config keys are what Agent Lightning's base config expects with verl 0.7.1 or 0.8.0 (the layout follows `calc_x`; I removed its tool-calling keys).
- That model name `auto` works with a real vLLM behind the proxy (the stub ignored it; the base URL path was confirmed).
- LoRA: `lora_rank` adds `lora_rank`, `lora_alpha` and `target_modules` to the model config from memory of verl's options. Not checked. The documentation
  of Agent Lightning is silent on LoRA; without it the 0.6B model is trained in full.
- Thinking mode on. The agent now asks the model not to think (`chat_template_kwargs`; `ENABLE_THINKING=1` keeps thinking). With it on, no run produced
  a scoreable reply.

## What is not built

- The Tuner has no router mode, so a trained router is not yet checked by a `RewardGuard`, versioned, rolled back, pinned in `slmesh.lock`, or served.
- No router-serving planner (an LLM-backed `learned-llm` planner).
- No run showing that the router improves. `make_scorer` raises `NotImplementedError` on purpose.

## Fixed on the first real trainer run (2026-11-29)

The verl trainer passes each whole task row as the rollout input. Our task builders wrapped the row as `{"input": {...}}`, so `input.text` pointed one
level too high and the controller could not start a single agent (`local.env_map path not found: input.text`). Rows are now flat. The earlier smoke test
missed it because it built rollout inputs by hand; it now uses `table_tasks`.

A second bug showed up on the next attempt: the controller also refuses a rollout if **any** mapped field is missing, and we mapped the replay fields
(`logged_route`, ...) for table tasks too. The trainer now writes one `env_map` per `reward_mode` (`agl_router.ENV_MAPS`).

**Where the Kaggle T4 run got to (2026-11-29).** The earlier `ninja: build stopped` was a linker error, `cannot find -lcuda` (Kaggle does have
`nvcc` 13.0; the explanation above about a missing toolkit is wrong). Fix: `ln -sf /usr/local/nvidia/lib64/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so`.
With that, the pins above, flat task rows and the table env_map, vLLM served, the agents ran and their event posts were accepted. Training then ran out
of GPU memory in verl's log-probability pass (micro-batches of 1, `gpu_memory_utilization=0.55`: tried to allocate 6.25 GiB with 1.99 GiB free).
No weight update has completed. Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; vLLM rejects it.

Capping `actor_rollout_ref.model.override_config.max_position_embeddings=1024` (tried 2026-11-29) did not change the allocation, so my guess that it
came from the 40,960 context length was wrong. The error is raised inside PyTorch's attention call (`**sdpa_kwargs`).

**Cause (found 2026-11-29 by reading the 1.0.3 source; fixed here, not yet re-run on a GPU).** Agent Lightning's default
`agentlightning.trace_aggregator.level` is `trajectory`, and in that mode every training row is padded to `trajectory_max_prompt_length` (2,048) plus
`trajectory_max_response_length` (8,192), not to `data.max_prompt_length` / `data.max_response_length`. An attention matrix over 10,240 tokens with 16
heads at 4 bytes is 6.25 GiB per row, and 25 GiB for four rows: the two allocations seen. The trainer now sets both trajectory lengths to
`${data.max_prompt_length}` and `${data.max_response_length}`, so command-line overrides of `data.*` apply too. Checked by merging the generated
overrides over the library's `config.yaml` (row length 10,240 before, 288 with 256 + 32).

**Re-run with the fix (Kaggle T4, 2026-11-29, toy tasks, same settings plus the two trajectory lengths).** Three training steps ran end to end: exit 0,
no out-of-memory error, no traceback, 32 rollouts with a reward in each step. **The model learned nothing:** every reward was -1.0 (no route found in the
reply), and `actor/pg_loss` and `actor/grad_norm` were 0.0. The training rows kept 32 response tokens each; the agent itself may request up to 256, and
the full replies were not inspected. A separate greedy check with `transformers` on four training messages, limited to 32 tokens, showed that with
Qwen3's default thinking mode the reply opens `<think>`, and that with `enable_thinking=False` it is one word (`big`, `big`, `small`, `big`).

**Re-run with thinking off (Kaggle T4, 2026-11-29).** The same run, with the request change patched into the uploaded copy of `agl_router.py`
(equivalent to the committed code). Exit 0, no out-of-memory error, no traceback, 32 samples trained per step, every reply 2 tokens.

| step | mean reward | `actor/grad_norm` | `actor/pg_loss` |
|---|---|---|---|
| 1 | 0.622 | 1.43 | -4.6e-09 |
| 2 | 0.546 | 0.38 | -2.4e-09 |
| 3 | 0.243 | 0.0 | 0.0 |

So real rewards reach the trainer and the update receives a gradient. The step 3 zero was not investigated (it would follow if every group of four
replies earned the same reward). Each step uses different messages, there are three steps at a learning rate of 1e-6 on 48 toy tasks, and the weights
were not compared before and after, so the reward trend says nothing either way.
