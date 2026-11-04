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

## Findings from running the built-ins on real models

Checked 2026-11-04 with Ollama 0.35.1, llama.cpp build 11960 (`llama-server --jinja`),
qwen3:0.6b, foundation-sec 1.1 8B Q4_K_M, functiongemma-270m Q8_0, gemma3:1b.
Raw outputs are in `tests/fixtures/` (re-capture with `research/capture_fixtures.py`).

- **Qwen3 via Ollama needs `think: false`.** The `/no_think` soft switch is not enough:
  Ollama puts reasoning in a hidden `thinking` field that still counts against
  `num_predict`. With `max_tokens: 256`, 9 of 20 classifier calls came back empty or
  cut off mid-JSON. Set `think: false` on the Ollama backend in `mesh.yaml`; after
  that, 20 of 20 parsed.
- **Judge adapters fail loudly.** If no label can be recovered, `parse` raises, the
  step is `ok: false` and the cascade falls through. Earlier versions silently
  returned `benign` at confidence 0.5.
- **Foundation-sec** wraps JSON in a code fence and often appends an "Explanation:"
  section; `extract_json` handles both. Its confidence is nearly constant (0.9 or 0.95).
- **FunctionGemma and the `developer` role.** `llama-server --jinja` renders the
  `developer` role correctly (checked with `/apply-template`): the preamble and the
  `<start_function_declaration>` blocks reach the model. No change is needed.
- **FunctionGemma and the OpenAI `tools` field.** `llama-server` also accepts
  `tools=[...]` and renders the declarations in the official format, but in our test
  it did not parse the model's call into `tool_calls`; the raw
  `<start_function_call>` text came back in `content`, and the model chose
  `no_action` for 9 of 10 scam messages. On the same 10 scams the `developer`-role
  path gave a call 9 times and a `flag_link` URL that actually appears in the message
  7 times. The built-in adapter therefore keeps the `developer` role. If you serve
  FunctionGemma elsewhere and prefer `tools`, subclass `FunctionGemmaActor` and parse
  `message.tool_calls`.
- **FunctionGemma arguments are not grounded.** Some calls carry invented values
  (for example `url: "$PLACEHOLDER:Invoice.pdf"`) and about 1 in 10 replies is a
  refusal in prose. The mesh already retries once and falls back to `warn_user`.
