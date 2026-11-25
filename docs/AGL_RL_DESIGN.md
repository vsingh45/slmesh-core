# Design: training the router with Agent Lightning from logged use (offline replay)

Status: design plus the foundations that need no GPU. The trainer itself (`agl-rl`) is **not built**, and nothing here has
been run against Agent Lightning, because it needs a Linux machine with an NVIDIA GPU that this project does not have yet.
Facts about Agent Lightning come from its v1.0 docs and example source (read 2026-11-24); see "What is unverified".

## Target: the router, not the classifier or the act node

The router (`planner`) picks one of five routes per message (`small`, `small>sec`, `sec`, `big`, `cascade`). That is a
small, discrete action with one clean reward per request (the existing reward in `learn/rewards.py`: right or wrong, minus
a cost term). The classifier already learns from labels (`tune`), so RL adds little there. The act node's reward depends on
a whole function call and is hard to define from "accepted". The router is also what the research asked for (RQ5: does an
RL-trained router beat the LinUCB bandit and the cascade?).

## The problem replay has to solve: feedback exists for one route only

A logged request records how the route the planner used turned out. It does not say how another route would have done.
So a trained policy can be credited only where it agrees with the log. Two consequences:

1. **The log must contain exploration.** If the logging planner always picks the same route for similar messages, no other
   route is ever observed, and a router trained from the log can only copy it. `learn.explore: <epsilon>` wraps the
   planner so that with probability epsilon a random route is used and the probability of the route actually used is stored
   (`trace.propensity`). It is off by default because exploratory requests are served by a possibly worse route.
2. **Unknown must not become zero.** Agent Lightning's trainer has a `reward_fillna_value` default of 0.0 (trainer
   configuration page). If a replayed rollout picks a route that was not logged and posts no reward, it would silently
   count as 0 reward. The replay agent must therefore post an explicit reward in every rollout, using one of two modes
   (`learn/replay.py`):
   - `ips`: reward / propensity when the route matches the log, 0 when it does not. Unbiased if the propensities are right
     and every route had a chance of being logged; high variance when propensities are small.
   - `matched`: the logged reward when the routes match, and the rollout is dropped from the batch otherwise (never filled
     with 0). Biased toward the logging policy, but low variance.

## Data flow

```
 serve (learn.explore on)         user feedback                        GPU machine (Linux + NVIDIA)
 mesh.run -> trace + propensity   POST /v1/feedback {event|label}
        |                                |                                    agl-server (gateway + proxy)
        v                                v                                            ^   |
 learn.log (runs.jsonl)          learn.events (events.jsonl)                           |   v
        \________________________________/                                  router agent: policy LLM picks a route
                         |  learn/replay.py: load_rollouts                   through AGL_OPENAI_BASE_URL;
                         v                                                   reward = replay_reward(route, rollout)
                 rollouts (text, logged route, propensity, reward) ------->  POSTed to AGL_EVENT_URL
                         |  to_tasks()                                                    |
                         '-------------------------------- task file ------------------->  verl trainer -> candidate router
                                                                                              |
   serve  <-- registry (numbered versions, slmesh.lock, rollback) <-- reward guard <----------'
```

Built (tested, no GPU): the event log (`learn/events.py`, `learn.events`), implicit events through
`/v1/feedback` and `mesh.feedback(event=...)` priced by `implicit_reward` with the cost term, exploration with propensities
(`planner/explore.py`, `learn.explore`), and the replay module (`learn/replay.py`: `load_rollouts`, `replay_reward`,
`ips_value`, `to_tasks`).

Also built: the reward guard (`learn/reward_guard.py`, below). Not built: the `agl-rl` trainer and its subprocess script, the
registry change for a router target, and an LLM-backed planner that serves the trained router.

## How it plugs into the existing guard, registry, lock and rollback

- **Registry, lock, rollback:** reuse `Tuner`. It is written for judge nodes, so it needs a `target: router` mode that stores
  the router adapter as the artifact, pins base model, adapter, replay-data and guard hashes in `slmesh.lock`, and keeps
  numbered versions with rollback, exactly as for the classifier.
- **Guard (built):** the classifier guard compares p(scam), which does not apply to a route choice, so a router gets a
  **`RewardGuard`** (`learn/reward_guard.py`). It holds labelled messages and the verdict and cost every route produces for
  each one. A router's scorer returns one route per guard message, and the guard looks up that route's outcome and prices it
  with the trainer's reward (`rewards.py`). A candidate is accepted only if, against the current router, mean reward does not
  drop by more than `tol`, scam recall and benign recall each do not drop by more than `tol`, and mean cost does not rise
  by more than `cost_tol` (relative; a router that always escalates could keep accuracy and triple the cost). Same rules as
  the classifier guard: at least 100 messages, both classes, `tol` of at least one item, frozen, near-duplicates of guard
  texts dropped from training. It has the same interface (`texts`, `metrics`, `accepts`, `sha`), so `Tuner` can use it once
  it has a router mode. `collect_outcomes(mesh, labelled, routes)` measures the outcome table by running each route with the
  real mesh (models are called messages x routes times, so do it once and keep the file). `reference()` gives each fixed
  route and an oracle that picks the best route per message, the yardsticks a candidate is read against.
- **Serving:** an LLM-backed planner (`learned-llm`) that asks the router model for a route. Its own call cost and latency
  must be counted in the reward's cost term, or the router will look cheaper than it is.

## Full information for the experiment, and what the recorded runs actually cover

The comparison in step 3 should not depend on partial logs. The research holds recorded runs where each arm's verdict and cost
is stored per message (`research/results/real-sms-v1/cascade/dev_records.json`, 200 messages; `eval2_records.json`, 600).
`research/router_records.py` turns them into guard-format rows. Checked 2026-11-24: they contain `small`, `sec`, `cascade` at
several thresholds and the gated route `small>sec?esc`, and **no runs of `big` or `small>sec`**. So a router trained on this
table chooses among four recorded routes, not all five. Production logs are the partial-information case; this table is the
full-information upper bound on what the learning algorithm can do.

## Headroom gate: is there anything for a router to learn on these data?

Disclosed: I looked at these numbers on 2026-11-24, before the step-3 experiment was registered, and the eval2 look was a
deliberate check of headroom, not of any trained router. With the default reward (`RewardConfig`) and the four routes above:

| Split | Best single route | Oracle (best route per message) | Messages where another route beats `small` |
|---|---|---|---|
| dev (200) | `small`: reward 0.9925 | 0.9925 (identical) | 0 |
| eval2 (600) | `small`: 0.9742 | 0.9790 | 2 |

The LoRA classifier alone is already within 0.005 reward of a perfect router. A router, learned by RL or any other way, cannot
gain more than that here, and 2 messages cannot separate two methods. **The step-3 experiment on the smishing data would
be uninformative, so no GPU should be rented for it.** Headroom is a precondition and is made a gate: before renting a GPU,
show on the training and test messages that (oracle reward − best fixed-route reward) is large enough that the difference
between two methods could be seen at the sample size used, with the margin fixed before the experiment is registered.

Where headroom could exist: a task where the first stage is weak and a stronger route helps, such as the Banking77 security
view on unseen intents (LoRA macro-F1 about 0.72, L5 and L10) with a stronger second stage. That needs per-message outcomes for
the other routes (running the 7B model through Ollama on those messages: local, no GPU rental). It is a measurement to do
first, and the alternative is to conclude that routing is not a promising target for this task and spend the effort elsewhere.

## Step 3 sketch (to be pre-registered after you review this design; not registered yet)

Only after the headroom gate is passed. Arms on the same messages: the LinUCB bandit (existing), the fixed routes, supervised LoRA
(`peft-lora`) trained to output the best route per message, and RL (`agl-rl`) with the same base model and LoRA setup. Metric: mean reward and its parts
(miss rate, cost) on messages never trained on; at least 3 seeds per arm (L10 showed a single seed can mislead by 5 points);
a margin and the decision rule fixed before any run. It needs a rented Linux GPU. I will ask before renting anything or
downloading more than 2 GB.

## Hazards, stated plainly

- **Implicit feedback is a biased label.** `accepted` is mapped to "the verdict was right", but a user can follow wrong
  advice, and can ignore right advice. Rewards from events are noisier than rewards from labels. `label` feedback, when it
  exists, is stronger and is used first.
- **IPS needs correct propensities and exploration.** With deterministic logging, IPS has no support for other routes.
- **LoRA with Agent Lightning is unconfirmed.** The docs mention no LoRA in the training path; the trainer is `verl`, which has
  its own LoRA options, not checked against the pinned versions. If it does not work, the RL arm trains the full 0.6B model,
  which is not "the same LoRA setup" as the supervised arm and must be reported as a difference.
- **Exploration costs real users.** Keep epsilon small and the feature off by default.

## What is unverified

Everything below comes from documentation and example source, not from running it:
- the reward is reported by the agent posting `{"event_type": "reward", "data": {"value": ...}}` to `AGL_EVENT_URL` with a
  Bearer key (Calc-X example); `emit_reward` is mentioned by third parties but was not found in the official files read;
- the proxy URL is per rollout (`/proxy/rollout/{rollout_id}/attempt/{attempt_id}/...`), injected as `AGL_OPENAI_BASE_URL`;
- installation: `uv sync` then `scripts/setup_verl.sh 0.8.0 cu130` (or `0.7.1 cu129`), CUDA 12.9 or 13.0, Python 3.12+, one A100
  for the quick start;
- whether the existing scaffold's single global `AGL_OPENAI_BASE_URL` works at all (it does not fit a per-rollout URL).
The first thing to do on a GPU machine is a small smoke test of the reward post and the proxy URL, before any training run.
