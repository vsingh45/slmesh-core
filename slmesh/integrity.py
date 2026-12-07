"""Check the files a mesh loads against slmesh.lock before anything is served.

Covered: each node's `weights` (files or folders, e.g. a GGUF or an adapter folder), skill, shortlist and `cwe_examples` files, the router
model, and the files of the version `slmesh auto` deployed. NOT covered: weights held by a model server that are not listed in `weights`
(Ollama's store, a remote server), a server that already holds old weights in memory, and an attacker who can also rewrite slmesh.lock."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


class TamperError(ValueError):
    pass


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def referenced(config: str | Path) -> list[str]:
    """Paths named by the mesh file (and by the deployed `slmesh auto` version), as written; relative ones are relative to the mesh file."""
    config = Path(config)
    cfg = yaml.safe_load(config.read_text()) or {}
    out: list[str] = []
    for n in (cfg.get("nodes") or {}).values():
        w = n.get("weights") or []
        out += [w] if isinstance(w, str) else list(w)
        out += [n[k] for k in ("skill", "cwe_examples") if n.get(k)]
        out += [v for k, v in (n.get("shortlist") or {}).items() if k not in ("k", "rank") and v]
    out += [b["path"] for b in (cfg.get("backends") or {}).values() if b.get("path")]
    planner = cfg.get("planner")
    if isinstance(planner, dict):
        out += [planner[k] for k in ("model", "load") if planner.get(k)]
    reg = config.parent / ".slmesh" / "registry.json"
    if reg.is_file():
        r = json.loads(reg.read_text())
        state = next((e["state"] for e in r.get("versions", []) if e.get("v") == r.get("active")), {})
        out += list(((state.get("routers") or {}).get("fallback") or {}).get("topics", {}).values())
        out += [c["path"] for c in (state.get("nodes") or {}).values() if c.get("path")]
    return sorted(set(map(str, out)))


def fingerprints(config: str | Path) -> dict[str, str]:
    """{path or path/inside/folder: sha256}. A named path that does not exist is left out, so verify() reports it as missing."""
    base = Path(config).parent
    out: dict[str, str] = {}
    for name in referenced(config):
        p = base / name  # an absolute name stays absolute
        if p.is_file():
            out[name] = _sha(p)
        elif p.is_dir():
            for f in sorted(x for x in p.rglob("*") if x.is_file()):
                out[f"{name}/{f.relative_to(p).as_posix()}"] = _sha(f)
    return out


def verify(config: str | Path) -> bool:
    """True if checked and unchanged, False if there is nothing to check against. Raises TamperError otherwise. A mesh file with
    `require_lock: true` refuses to start without a lock."""
    config = Path(config)
    lock = config.parent / "slmesh.lock"
    required = bool((yaml.safe_load(config.read_text()) or {}).get("require_lock"))
    pinned = json.loads(lock.read_text()).get("files") if lock.is_file() else None
    if pinned is None:
        if required:
            raise TamperError("require_lock is set but there is no slmesh.lock with file hashes; run `slmesh lock` on files you trust")
        return False
    now = fingerprints(config)
    bad = ([f"changed: {k}" for k in pinned if k in now and now[k] != pinned[k]] + [f"missing: {k}" for k in pinned if k not in now]
           + [f"not in lock: {k}" for k in now if k not in pinned])
    if bad:
        raise TamperError("files differ from slmesh.lock; nothing is served. " + "; ".join(bad[:5])
                          + ". If you changed them yourself, run `slmesh lock`.")
    return True
