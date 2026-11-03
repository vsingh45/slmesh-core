# Adding a node

A node is a model plus an **adapter** that hides its quirks. Adding one takes three pieces.

## 1. Write the adapter

Add a class to `slmesh/nodes/adapters.py` (or your own module) with:

```python
class MyAdapter:
    kind = "my_kind"          # unique name used in mesh.yaml
    stop = None               # stop tokens, if the model needs them

    def format(self, step, ctx) -> list[dict]:
        # Build the messages exactly how THIS model wants them:
        # roles it supports, template quirks, output instructions.
        ...

    def parse(self, raw: str) -> dict:
        # Turn raw text into structured output. Be forgiving: small models
        # wrap JSON in prose, code fences, or <think> blocks.
        ...
```

Register it in `ADAPTERS`. Judging adapters must return `label` and `confidence`.

Known quirks handled by the built-ins:

| Model | Quirk | Where handled |
|---|---|---|
| Qwen3 | Thinks by default | appends `/no_think`, strips `<think>` |
| FunctionGemma | Needs `developer` role + exact preamble; emits `<start_function_call>` | `FunctionGemmaActor` |
| Gemma 3 | No system role | instructions go in the user turn |
| Foundation-sec | Often wraps JSON in code fences | `extract_json` |

## 2. Write the model card

`slmesh/cards/<id>.yaml` with `id`, `vendor`, `params`, `min_memory`,
`capabilities`, `template`, `license`, and `cost_units` (relative cost used by
routers and evals).

## 3. Test it

- Unit tests for `parse` on real samples of the model's output (good, messy, broken).
- Add a `SimProfile` in `slmesh/backends/simulated.py` so experiments can include it.
- Run it for real once and paste a few raw outputs into the tests.
