"""Inference engines the mesh can talk to, which hardware each suits, and a read-only look at this machine.

The mesh does not run models itself: a backend sends HTTP requests to a server (see docs/serving.md). Which server is best depends on the
hardware, so this module lists the engines, how to start each, how far each has been verified, and recommends some for the machine it runs on.
Every engine except Ollama (its own API, backend type `ollama`) speaks the OpenAI chat API, so a node uses it through backend type `openai`
or through the shorthand type named below, which only fills in the engine's default port.

`tested` is honest, not aspirational: it says what has actually been run. Hardware lines summarise each project's own documentation and
can be out of date; check them before relying on one.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Engine:
    name: str          # also the backend `type` shorthand (ollama is its own backend type)
    hardware: str
    port: int
    install: str
    launch: str
    tested: str
    note: str = ""


ENGINES: dict[str, Engine] = {e.name: e for e in (
    Engine("ollama", "macOS (Metal); Linux and Windows (NVIDIA, AMD); CPU", 11434,
           "https://ollama.com/download", "ollama serve   (then: ollama pull <model>)",
           "yes: Apple silicon (the 0.6B and 7B models, an exported LoRA)",
           "easiest to run; imports a merged LoRA with `slmesh tune ... serve`"),
    Engine("llama-cpp", "macOS (Metal); Linux and Windows (CUDA, ROCm or Vulkan builds); CPU", 8080,
           "brew install llama.cpp, or build github.com/ggml-org/llama.cpp",
           "llama-server -m <model.gguf> --port 8080 --jinja",
           "yes: Apple silicon (an 8B security model and a 270M function-calling model)",
           "needs a GGUF file; good CPU fallback"),
    Engine("mlx", "Apple silicon only", 8080, "pip install mlx-lm",
           "python -m mlx_lm.server --model <HF id or folder> --port 8080   (add --adapter-path <dir> for a LoRA)",
           "yes (2026-11-25): served a 0.6B model and a mesh node got a verdict through it; --adapter-path not tried",
           "can serve a LoRA adapter directly, no merge step"),
    Engine("vllm", "Linux with an NVIDIA GPU (AMD builds exist; check the docs)", 8000,
           "pip install vllm   (needs a supported GPU and CUDA)", "vllm serve <model> --port 8000",
           "no: no GPU was available", "built for many concurrent requests"),
    Engine("sglang", "Linux with an NVIDIA GPU (AMD support varies; check the docs)", 30000,
           "pip install sglang   (see its docs for your CUDA version)",
           "python -m sglang.launch_server --model-path <model> --port 30000",
           "no: no GPU was available", "reuses the shared prompt prefix across requests"),
)}
# Backend `type` shorthands for OpenAI-compatible engines: type -> default port (base_url defaults to http://localhost:<port>/v1)
OPENAI_ENGINES: dict[str, int] = {n: e.port for n, e in ENGINES.items() if n != "ollama"}


@dataclass(frozen=True)
class Hardware:
    os: str            # darwin | linux | windows | other
    arch: str
    apple_silicon: bool
    nvidia: bool
    amd: bool

    def describe(self) -> str:
        gpu = "Apple silicon GPU (Metal)" if self.apple_silicon else "NVIDIA GPU" if self.nvidia else "AMD GPU" if self.amd else "no GPU found (CPU only)"
        return f"{self.os} {self.arch}, {gpu}"


def detect_hardware(run=subprocess.run, which=shutil.which, system=platform.system, machine=platform.machine) -> Hardware:
    """Read-only look at this machine. A GPU is reported only if its vendor tool runs and lists one."""
    sysname = {"Darwin": "darwin", "Linux": "linux", "Windows": "windows"}.get(system(), "other")
    arch = machine().lower()
    nvidia = False
    if which("nvidia-smi"):
        try:
            r = run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            nvidia = r.returncode == 0 and "GPU" in r.stdout
        except Exception:
            nvidia = False
    amd = bool(which("rocm-smi") or which("amd-smi")) and not nvidia
    return Hardware(sysname, arch, sysname == "darwin" and arch in ("arm64", "aarch64"), nvidia, amd)


def recommend(hw: Hardware) -> list[tuple[Engine, str]]:
    """Engines to try on this hardware, best first, each with the reason. Not a benchmark: no engine was timed against another."""
    E = ENGINES
    if hw.apple_silicon:
        return [(E["ollama"], "simplest on a Mac, uses the Metal GPU"), (E["mlx"], "Apple-only, can serve a LoRA adapter directly"),
                (E["llama-cpp"], "Metal GPU; needs a GGUF file")]
    if hw.nvidia:
        gpu = [(E["vllm"], "built for many concurrent requests"), (E["sglang"], "prefix reuse across requests")] if hw.os == "linux" else []
        return gpu + [(E["llama-cpp"], "CUDA build, single-user friendly"), (E["ollama"], "simplest to run")]
    if hw.amd:
        return [(E["ollama"], "simplest; AMD GPUs supported on some setups"), (E["llama-cpp"], "ROCm or Vulkan build"),
                (E["vllm"], "ROCm build exists; check its docs")]
    return [(E["llama-cpp"], "runs well on CPU with a quantised GGUF"), (E["ollama"], "simplest to run")]
