# `slmesh auto`

```bash
slmesh auto mesh.yaml --data examples.jsonl
```

Overrides only: `--no-serve`, `--router-model`, `--trainer mlx-lora|peft-lora|agl-rl|apo|none`. After the first run, `slmesh auto mesh.yaml`
(no `--data`) serves what is deployed; `slmesh rollback mesh.yaml N` goes back to version N.

## Examples file

One JSON object per line: `text`, `answer` (or `label`), and optionally `domain` (which specialist the request belongs to; default
`general`), `metric` (`label` default, `letter`, `cwe`, `exact`). At least 667 examples, so the guard set has 100.

## mesh.yaml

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

## Steps

1. Hardware and disk. 2. Missing models; asks first if more than 2 GB. 3. Split train / dev / guard / test with a fixed seed, kept in
`.slmesh/split.json`. 4. Bake-off: every node once, cached. 5. Nodes: a tfidf-lr node (scam/benign data only, since that format is
binary), a LoRA on the small node (not on CPU-only machines). 6. Router. 7. Guard. 8. Deploy: `.slmesh/registry.json`,
`decisions.jsonl`, `slmesh.lock`. 9. Serve and learn. 10. Summary.

## Routing

1. If a tfidf-lr node is at least `keep_conf` sure (picked on dev: right at least 99% of the time), its answer stands.
2. Otherwise the live router names one node: the learned Qwen3-0.6B router (thinking off; a reply that is not exactly one node name goes
   to the fallback), the skill-table bandit, or the fallback (TF-IDF topic model plus first-pass confidence threshold).

The best route in the training data is the cheapest node that was right, else the strongest node. Reward: correct minus 0.3 x cost/40.
A candidate router goes live only if its guard reward is higher than the live one's, it sends at most 2% of off-task guard items to a
specialist, and its p95 decision time is within the budget.

## Trainers by hardware, and how far each has run

| machine | nodes | router | verified |
|---|---|---|---|
| Apple silicon | mlx-lora | mlx-lora, served through Ollama | run end to end on real data and models (block L18): NOT SHOWN, the trained router sent 1.7% of security requests to the specialist |
| Linux + NVIDIA | peft-lora | peft-lora, then Agent Lightning + verl GRPO | not run end to end; verl output is used only if it leaves a merged model in `.slmesh/run*/agl/merged` |
| CPU only | skipped | Agent Lightning APO on the router prompt + bandit | APO needs `agentlightning[apo]==0.3.0` in `auto.python` (Agent Lightning 1.0 has no APO); ran once against a fake OpenAI server on a Mac (2026-12-05, SIMULATED), never on real models |

If the router cannot meet the misroute limit with Qwen3-0.6B, the next model to try is Qwen3-1.7B (same family).
