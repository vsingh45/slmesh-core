"""Where a model lives, how big it is, whether it is on this machine, and a download that only happens when the user agrees.

The tool never fetches weights by itself. Serving models come from Ollama (`ollama pull`) or a llama.cpp/OpenAI-compatible server the user runs.
Trainers load a base model from the Hugging Face cache; they run with HF_HUB_OFFLINE=1 unless the trainer config sets allow_download: true, so a
missing model is a clear error and not a silent multi-gigabyte download. `pull` is the one place a download starts: it shows the size when it can
find it, checks free disk, and asks unless --yes is given.
Sizes come from the public Hugging Face and Ollama registry APIs (only the model name is sent) and are best effort: unknown is reported as unknown.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Callable

GIB = 1024 ** 3
BIG_DOWNLOAD = 2 * GIB          # above this a download is called out as large
DISK_MARGIN = 1 * GIB           # always leave at least this much free after a download
DISK_FACTOR = 1.25              # and room for 25% more than the stated size (partial files, unpacking)
LOW_DISK = 3 * GIB              # warn when free space on the model disk is below this


def fmt_bytes(n: int | None) -> str:
    if n is None:
        return "unknown size"
    return f"{n / GIB:.1f} GB" if n >= GIB / 10 else f"{n / 1024 ** 2:.0f} MB"


def http_get_json(url: str, timeout: float = 2.0, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def hf_cached(model_id: str) -> bool:
    """True if model_id is a local folder, or a Hugging Face repo with a downloaded snapshot in the cache."""
    if Path(model_id).expanduser().exists():
        return True
    snaps = hf_cache_dir() / f"models--{model_id.replace('/', '--')}" / "snapshots"
    return snaps.is_dir() and any((s / "config.json").exists() for s in snaps.iterdir() if s.is_dir())


def hf_size(model_id: str, get: Callable = http_get_json) -> int | None:
    """Total size of the repo's files (an upper bound: a repo may hold several formats), or None if it cannot be found."""
    try:
        info = get(f"https://huggingface.co/api/models/{model_id}?blobs=true", timeout=5.0)
        sizes = [s.get("size") for s in info.get("siblings", [])]
        return sum(s for s in sizes if isinstance(s, int)) or None
    except Exception:
        return None


def _ollama_ref(name: str) -> tuple[str, str, str]:
    base, _, tag = name.partition(":")
    ns, _, model = base.rpartition("/")
    return (ns or "library"), model, (tag or "latest")


def ollama_size(name: str, get: Callable = http_get_json) -> int | None:
    ns, model, tag = _ollama_ref(name)
    try:
        m = get(f"https://registry.ollama.ai/v2/{ns}/{model}/manifests/{tag}", timeout=5.0,
                headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"})
        return sum(l.get("size", 0) for l in m.get("layers", [])) + (m.get("config") or {}).get("size", 0) or None
    except Exception:
        return None


def ollama_installed(base_url: str, get: Callable = http_get_json) -> set[str] | None:
    """Names of the models the Ollama server has, or None if the server cannot be reached."""
    try:
        return {m["name"] for m in get(f"{base_url.rstrip('/')}/api/tags", timeout=2.0).get("models", [])}
    except Exception:
        return None


def free_bytes(path: str | Path) -> int:
    p = Path(path).expanduser()
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def disk_ok(size: int | None, free: int) -> tuple[bool, str]:
    """Is there room for a download of `size` bytes? Unknown size passes only if the disk is not already low."""
    if size is None:
        return (free >= LOW_DISK, "" if free >= LOW_DISK else f"only {fmt_bytes(free)} free and the download size is unknown")
    need = int(size * DISK_FACTOR) + DISK_MARGIN
    return (free >= need, "" if free >= need else f"needs about {fmt_bytes(need)} free, {fmt_bytes(free)} available")


def cached(target: str, ollama_url: str = "http://localhost:11434", get: Callable = http_get_json) -> bool | None:
    """Is `hf:ID` or `ollama:NAME` already on this machine? None if that cannot be told (Ollama not reachable)."""
    kind, _, name = target.partition(":")
    if kind == "hf":
        return hf_cached(name)
    if kind == "ollama":
        have = ollama_installed(ollama_url, get)
        if have is None:
            return None
        return name in have or (":" not in name and f"{name}:latest" in have)
    raise ValueError(f"target must start with 'hf:' or 'ollama:', got {target!r}")


def pull(target: str, *, yes: bool = False, python: str | None = None, runner: Callable = subprocess.run,
         ask: Callable[[str], str] = input, interactive: bool | None = None, size_fn: Callable | None = None,
         free_fn: Callable = free_bytes, ollama_url: str = "http://localhost:11434", out: Callable = print) -> int:
    """Download one model after showing its size and checking the disk; asks unless yes. Returns an exit code."""
    kind, _, name = target.partition(":")
    if kind not in ("hf", "ollama") or not name:
        out(f"error: target must be hf:<repo id> or ollama:<name>, got {target!r}")
        return 2
    state = cached(target, ollama_url)
    if state:
        out(f"{target} is already on this machine; nothing to download")
        return 0
    if state is None:
        out("error: cannot reach Ollama (is it running?); start it, then try again")
        return 1
    size = (size_fn or (hf_size if kind == "hf" else ollama_size))(name)
    where = hf_cache_dir() if kind == "hf" else Path.home() / ".ollama"
    free = free_fn(where)
    out(f"{target}: {'up to ' if kind == 'hf' and size else ''}{fmt_bytes(size)} to download; {fmt_bytes(free)} free at {where}")
    if size is not None and size > BIG_DOWNLOAD:
        out(f"note: this is a large download (more than {fmt_bytes(BIG_DOWNLOAD)})")
    ok, why = disk_ok(size, free)
    if not ok:
        out(f"refusing: {why}. Free some space first.")
        return 1
    if not yes:
        tty = sys.stdin.isatty() if interactive is None else interactive
        if not tty:
            out("refusing: not an interactive terminal and --yes was not given")
            return 1
        if ask("Download it? [y/N] ").strip().lower() not in ("y", "yes"):
            out("cancelled; nothing was downloaded")
            return 1
    if kind == "ollama":
        cmd = ["ollama", "pull", name]
        env = None
    else:
        code = "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))"
        cmd = [python or sys.executable, "-c", code, name]
        env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    r = runner(cmd, env=env)
    if getattr(r, "returncode", 1) != 0:
        out(f"error: the download failed (exit {r.returncode})")
        return 1
    out(f"done: {target}")
    return 0
