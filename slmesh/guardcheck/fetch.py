"""Fetch the fixed prompt-injection detector the first time `slmesh guard` is used, check it, and keep it in a cache.

Which files, from which Hugging Face repo and revision, with which checksums, is written in data/guard-detector.json (the
repo field stays null until the weights are published). Nothing is downloaded without a yes, and nothing is used that does not
match the checksums.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Callable

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "guard-detector.json"


def cache_dir() -> Path:
    return Path(os.environ.get("SLMESH_HOME") or "~/.cache/slmesh").expanduser() / "guard"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hf_download(repo: str, revision: str, files: list[str], target: Path) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ValueError("downloading needs huggingface_hub: pip install huggingface_hub") from None
    snapshot_download(repo, repo_type="model", revision=revision, local_dir=target, allow_patterns=files)


def ensure_model(manifest: dict | None = None, root: Path | None = None, yes: bool = False,
                 download: Callable[[str, str, list[str], Path], None] = hf_download,
                 ask: Callable[[str], str] = input, out: Callable[[str], None] = print) -> Path:
    """The folder of the fixed detector, downloaded and verified if it is not in the cache yet."""
    m = manifest or json.loads(MANIFEST.read_text())
    if not m.get("repo") or not m.get("revision"):
        raise ValueError("the fixed detector has not been published yet. Use --model FOLDER with a model you trained, or --rules "
                         "for the keyword rules")
    files = m["files"]
    folder = (root or cache_dir()) / f"{m['version']}-{m['revision'][:10]}"
    marker = folder / ".verified"
    if marker.is_file() and all((folder / n).is_file() and (folder / n).stat().st_size == f["bytes"] for n, f in files.items()):
        return folder
    total = sum(f["bytes"] for f in files.values())
    out(f"The detector {m['version']} is not on this machine: {total / 1e6:.0f} MB from huggingface.co/{m['repo']}, "
        f"kept in {folder}")
    if not yes:
        if not sys.stdin.isatty() and ask is input:
            raise ValueError("it needs a download: run once in a terminal to answer, or add --yes")
        if ask("Download it? [y/N] ").strip().lower() not in ("y", "yes"):
            raise ValueError("not downloaded; use --model FOLDER or --rules instead")
    partial = folder.with_name(folder.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    download(m["repo"], m["revision"], list(files), partial)
    bad = [n for n, f in files.items() if not (partial / n).is_file() or sha256(partial / n) != f["sha256"]]
    if bad:
        shutil.rmtree(partial, ignore_errors=True)
        raise ValueError(f"the downloaded file(s) {', '.join(bad)} do not match the published checksums; nothing was kept")
    (partial / ".verified").write_text(m["revision"] + "\n")
    shutil.rmtree(folder, ignore_errors=True)
    partial.rename(folder)
    out(f"saved and checked: {folder}")
    return folder
