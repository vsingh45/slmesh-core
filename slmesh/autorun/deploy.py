"""Versions of what `slmesh auto` deploys: <mesh folder>/.slmesh/registry.json, every accept and reject in decisions.jsonl, slmesh.lock,
and rollback. A version is a complete state (nodes changed from mesh.yaml, the routers, thresholds); rolling back only changes which
version is active, nothing is deleted."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from ..config import make_lock

WORK = ".slmesh"


class Registry:
    def __init__(self, work: str | Path):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.path = self.work / "registry.json"
        self.log_path = self.work / "decisions.jsonl"

    def load(self) -> dict[str, Any]:
        return json.loads(self.path.read_text()) if self.path.exists() else {"active": 0, "versions": []}

    def _save(self, reg: dict) -> None:
        tmp = self.path.with_name(f".registry.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(reg, indent=1))
        os.replace(tmp, self.path)

    def active(self) -> dict[str, Any] | None:
        reg = self.load()
        return next((e for e in reg["versions"] if e["v"] == reg["active"]), None)

    def decision(self, part: str, accepted: bool, why: str, **extra) -> dict:
        d = {"ts": time.time(), "part": part, "accepted": bool(accepted), "why": why, **extra}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(d) + "\n")
        return d

    def add(self, state: dict, config: str | Path) -> int:
        reg = self.load()
        v = len(reg["versions"]) + 1
        reg["versions"].append({"v": v, "ts": time.time(), "state": state})
        reg["active"] = v
        self._save(reg)
        write_lock(config, self)
        return v

    def rollback(self, v: int, config: str | Path) -> None:
        reg = self.load()
        if not any(e["v"] == v for e in reg["versions"]):
            raise ValueError(f"version {v} does not exist (versions: {[e['v'] for e in reg['versions']] or 'none'})")
        reg["active"] = v
        self._save(reg)
        self.decision("rollback", True, f"active version set to {v}")
        write_lock(config, self)


def _sha_file(p: str | Path) -> str | None:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else None


def write_lock(config: str | Path, registry: Registry) -> Path:
    lock = make_lock(config)
    e = registry.active()
    if e:
        s = e["state"]
        files = {n: _sha_file(p) for n, p in s["routers"]["fallback"]["topics"].items()}
        files.update({n: _sha_file(c["path"]) for n, c in s["nodes"].items() if c.get("path")})
        lock["auto"] = {"version": e["v"], "live_router": s["live"], "files": files,
                        "state_sha": hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:16]}
    out = Path(config).parent / "slmesh.lock"
    out.write_text(json.dumps(lock, indent=2) + "\n")
    return out
