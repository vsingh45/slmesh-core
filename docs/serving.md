# Serving models, checking them, and fetching them

## How the mesh calls a model

A node in `mesh.yaml` names a model and a backend; the backend sends an HTTP request and the mesh parses the reply. There is no model code in the
tool itself.

| Backend `type` | Talks to | Used for |
|---|---|---|
| `ollama` | Ollama's `/api/chat` | local models, including a LoRA exported with `slmesh tune ... serve` |
| `openai` | any OpenAI-compatible `/chat/completions` server | `llama-server` (llama.cpp) running a GGUF, or a hosted API |
| `tfidf-lr` | nothing: in-process, numpy only | the cheap first stage; the shipped banking example |
| `simulated` | nothing: tests and experiments | |

So a user must have each LLM node's server running with its model loaded. The tool does not deploy one. Training (`mlx-lora`, `peft-lora`) runs in a
separate Python process that loads the base model directly, and needs no server.

## Checking, and fetching on purpose

- `slmesh doctor mesh.yaml [--deep]` is read-only. It checks each node (Ollama: server up and model installed; OpenAI-compatible server: `/models`
  answers; `tfidf-lr`: the file exists), the trainer's base model (local folder or Hugging Face cache), the trainer's interpreter (`--deep` also
  imports its libraries), free disk, and whether `ollama` is installed for `tune serve`. Each problem prints the command that fixes it. Exit code 1
  if anything required is missing or down.
- `slmesh up` runs the same check without `--deep`, prints only the problems, and serves anyway.
- `slmesh models pull hf:<repo id>` or `ollama:<name>` is the one place a download starts. It looks up the size from the public Hugging Face or
  Ollama registry (only the model name is sent; failure shows as "unknown size"), calls out anything over 2 GB, refuses if the disk would be left with
  less than the download plus 25% and 1 GB, and asks for confirmation. Without a terminal it refuses unless `--yes` is given.
- Training and scoring subprocesses set `HF_HUB_OFFLINE=1` unless the trainer config sets `allow_download: true`. A model that is not on this machine
  is then a clear error, not a silent multi-gigabyte download, and `slmesh tune ... run` says how to fetch it before it starts.

Not done: pinning the exact model revision in `slmesh.lock` (the lock records names and hashes of what was trained, not the revision of a downloaded
base model); checking Ollama or `llama-server` model files beyond "the server lists it"; sizes for private or gated repos (shown as unknown).

## SGLang, vLLM and other GPU servers (untested)

SGLang and vLLM are serving engines like `llama-server`. As far as I know they expose an OpenAI-compatible endpoint, so a node should work by
pointing an `openai` backend at them:

```yaml
backends:
  gpu: { type: openai, base_url: "http://gpu-host:30000/v1" }
nodes:
  security: { model: "<model name the server loaded>", backend: gpu, adapter: security, card: foundation-sec-8b-instruct }
```

**This has not been tried.** Open questions to check on a real machine: whether the server returns token log-probabilities in the format
`confidence: logprobs` needs, how it treats the `model` field, and whether it is faster for this workload. They target Linux with GPUs and, as far as
I know, do not run on macOS. Nothing shows that inference speed is the bottleneck today (the cheap stage answers in about a millisecond with TF-IDF,
about 0.2 s with the 0.6B model), so measure before switching.
