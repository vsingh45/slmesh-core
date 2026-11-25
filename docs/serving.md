# Serving models, checking them, and fetching them

## How the mesh calls a model

A node in `mesh.yaml` names a model and a backend; the backend sends an HTTP request and the mesh parses the reply. There is no model code in the
tool itself.

| Backend `type` | Talks to | Used for |
|---|---|---|
| `ollama` | Ollama's `/api/chat` | local models, including a LoRA exported with `slmesh tune ... serve` |
| `openai` | any OpenAI-compatible `/chat/completions` server | `llama-server` (llama.cpp) running a GGUF, or a hosted API |
| `llama-cpp`, `mlx`, `vllm`, `sglang` | shorthand for `openai` with that engine's default port | see the engine table below |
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

## Which inference engine for which hardware

The mesh only sends HTTP requests, so the engine is a choice about the machine the model runs on, and a mesh can mix them (a cheap stage on a laptop,
a big model on a GPU host). `slmesh engines` prints this machine's hardware, the engines suited to it and how to start each. Hardware columns
summarise each project's own documentation and may be out of date. "Verified" means it was actually run for this project.

| Engine (`type:`) | Hardware | Default port | Verified |
|---|---|---|---|
| `ollama` | macOS (Metal); Linux and Windows (NVIDIA, AMD); CPU | 11434 | yes, on Apple silicon |
| `llama-cpp` (`llama-server`) | macOS (Metal); Linux and Windows (CUDA, ROCm or Vulkan builds); CPU | 8080 | yes, on Apple silicon |
| `mlx` (`mlx_lm.server`) | Apple silicon only | 8080 | yes, on Apple silicon: a mesh node got a verdict through it; `--adapter-path` and log-probability confidence not tried |
| `vllm` | Linux with an NVIDIA GPU (AMD builds exist) | 8000 | **no**: no GPU was available |
| `sglang` | Linux with an NVIDIA GPU (AMD support varies) | 30000 | **no**: no GPU was available |

```yaml
backends:
  gpu: { type: vllm, base_url: "http://gpu-host:8000/v1" }   # or sglang; base_url is optional if it runs on this machine's default port
nodes:
  security: { model: "<the name the server loaded>", backend: gpu, adapter: security, card: foundation-sec-8b-instruct }
```

What is not known, and has to be checked on a real GPU machine before relying on vllm or sglang: whether the server returns token log-probabilities in the
format `confidence: logprobs` reads, how it treats the `model` field, and whether it is faster for this workload. No engine has been timed against
another here, and nothing shows that inference speed is the bottleneck today (the cheap stage answers in about a millisecond with TF-IDF, about
0.2 s with the 0.6B model). Training is separate: `mlx-lora` trains on Apple silicon, `peft-lora` on CUDA, Apple MPS or CPU
(`docs/peft-lora.md`).
