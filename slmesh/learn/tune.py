"""Task-agnostic fine-tuning pipeline for a judge node (trainer-pluggable, guard-gated).

  labelled feedback (LabelStore) ──► export_sft (node's own adapter prompt) ──► Trainer.train
      ──► candidate artifact ──► shared Guard (learn/guard.py) ──► accept: new version
                                                                              reject: keep old

The task lives in the node's adapter (prompt + label schema) and the user's guard set, so nothing
here is specific to one dataset. A Trainer is any object with `train(examples, out_dir) -> Path`;
real ones (LoRA, Agent Lightning) are optional extras and live outside the core.
Tuning never touches model weights it did not produce: accepted artifacts are versioned files in a
registry, pinned in slmesh.lock, and rollback only changes which version is active.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

from ..bus import Context
from ..types import Step
from .guard import Guard, NearDup

JUDGE_KINDS = ("classifier", "security", "generalist")


class LabelStore:
    """Append-only JSONL of labelled feedback: {"text", "label", "source", "ts"}.
    Only explicit labels (a person or ground truth said what the message was) are SFT data;
    implicit signals (accepted, undone) are reserved for the reward-based Agent Lightning trainer."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._counted = (0, 0)  # (bytes already counted, complete rows in them)

    def count(self) -> int:
        """Number of complete rows, read incrementally (only bytes appended since the last call), so checking
        whether a run is due costs O(new labels), not O(all labels)."""
        if not self.path.exists():
            return 0
        off, n = self._counted
        size = self.path.stat().st_size
        if size < off:  # file was replaced or truncated: count again from the start
            off, n = 0, 0
        with open(self.path, "rb") as f:
            f.seek(off)
            chunk = f.read()
        end = chunk.rfind(b"\n") + 1  # ignore a last line that is still being written
        n += sum(1 for line in chunk[:end].split(b"\n") if line.strip())
        self._counted = (off + end, n)
        return n

    def add(self, text: str, label: str, source: str = "explicit", origin: str | None = None) -> None:
        self.add_many([(text, label)], source=source, origin=origin)

    def add_many(self, items: Iterable[tuple[str, str]], source: str = "explicit",
                 origin: str | None = None) -> int:
        rows = []
        for text, label in items:
            if label not in ("scam", "benign"):
                raise ValueError(f"label must be 'scam' or 'benign', got {label!r}")
            r = {"text": text, "label": label, "source": source, "ts": time.time()}
            if origin:
                r["origin"] = origin
            rows.append(json.dumps(r) + "\n")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write("".join(rows))
        return len(rows)

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = [l for l in self.path.read_text().splitlines() if l.strip()]
        out = []
        for i, l in enumerate(lines):
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                if i != len(lines) - 1:  # only a last line still being written may be incomplete
                    raise
        return out


def read_labelled_file(path: str | Path, mapping: dict[str, str] | None = None, text_field: str = "text",
                       label_field: str = "label") -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Read a user's labelled file (.jsonl, or .csv with a header row) for import into the label store.
    `mapping` renames labels (e.g. {"security": "scam", "other": "benign"}). Returns the (text, label) pairs
    and counts of skipped rows by reason; nothing is written here."""
    import csv
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, newline="") as f:
            raw = list(csv.DictReader(f))
    else:
        raw = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    mapping = mapping or {}
    items, skipped = [], {"no_text": 0, "unknown_label": 0}
    for r in raw:
        text = str(r.get(text_field) or "").strip()
        label = str(r.get(label_field) or "").strip()
        label = mapping.get(label, label).lower()
        if not text:
            skipped["no_text"] += 1
        elif label not in ("scam", "benign"):
            skipped["unknown_label"] += 1
        else:
            items.append((text, label))
    return items, skipped


def export_sft(node, rows: list[dict[str, Any]], holdout: Iterable[str] = ()) -> list[dict]:
    """Turn labelled rows into chat training examples using the node's own adapter, so the
    prompt the model is trained on is exactly the prompt it will see. Only explicit labels are
    used. Texts that are exact or near duplicates (Jaccard >= 0.8) of any `holdout` text (guard
    and test sets) are dropped, as are repeated texts; the latest label for a text wins."""
    if node.adapter.kind not in JUDGE_KINDS:
        raise NotImplementedError(f"tuning supports judge nodes {JUDGE_KINDS}, not '{node.adapter.kind}'")
    latest: dict[str, str] = {}
    for r in rows:
        if r.get("source", "explicit") == "explicit":
            latest[r["text"]] = r["label"]
    near = NearDup(holdout)
    out = []
    for text, label in latest.items():
        if near(text):
            continue
        msgs = node.adapter.format(Step(node=node.name, task=node.adapter.kind, payload={}),
                                   Context(user_text=text))
        out.append({"messages": msgs,
                    "completion": json.dumps({"label": label, "confidence": 1.0})})
    return out


class Trainer(Protocol):
    name: str

    def train(self, examples: list[dict], out_dir: Path) -> Path:
        """Fit a candidate on `examples` and return the path of the artifact it wrote."""

    def make_scorer(self, node, guard: Guard) -> "Scorer":
        """Return fn(artifact or None) -> p(scam) per guard item, serving the node with that
        artifact (None = the current, untuned node)."""


# Trainers register by name; real ones (LoRA, Agent Lightning) are optional extras that call
# register_trainer on import, so the core never depends on them.
TRAINERS: dict[str, Callable[[dict], Trainer]] = {}


def register_trainer(name: str, factory: Callable[[dict], Trainer]) -> None:
    TRAINERS[name] = factory


Scorer = Callable[[Path | None], Sequence[float]]  # artifact (None = current) -> p(scam) per guard item


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")) if path.is_dir() else [path]:
        if p.is_file():
            h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _json_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _adapters_sha() -> str:
    return hashlib.sha256((Path(__file__).parent.parent / "nodes" / "adapters.py").read_bytes()).hexdigest()[:16]


class Tuner:
    def __init__(self, node, trainer: Trainer, store: LabelStore, scorer: Scorer, guard: Guard,
                 dir: str | Path, min_new: int = 50, holdout: Iterable[str] = ()):
        self.node, self.trainer, self.store, self.scorer, self.guard = node, trainer, store, scorer, guard
        self.min_new = min_new
        self.holdout = list(guard.texts) + list(holdout)  # guard + test: never trained on
        self.dir = Path(dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.dir / "registry.json"
        self.registry = self._load()

    def _load(self) -> dict[str, Any]:
        """Read the registry from disk. Called before every read-modify-write, so a running server and the
        CLI (rollback, run) never act on a stale copy."""
        if self.registry_path.exists():
            return json.loads(self.registry_path.read_text())
        return {"node": self.node.name, "active": 0, "versions": []}

    def reload(self) -> None:
        self.registry = self._load()

    @property
    def active(self) -> int:
        return self.registry["active"]

    def _save(self) -> None:
        """Atomic: write a temporary file, then rename it over the registry (a crash never leaves half a file)."""
        tmp = self.registry_path.with_name(f".registry.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(self.registry, indent=2))
        os.replace(tmp, self.registry_path)

    @contextmanager
    def _exclusive(self):
        """One tuning run at a time per tune dir, across processes (server thread and CLI)."""
        with open(self.dir / ".tune.lock", "w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"another tuning run is already using {self.dir}") from None
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def due(self) -> bool:
        self.reload()
        used = self.registry["versions"][-1]["n_rows"] if self.registry["versions"] else 0
        return self.store.count() - used >= self.min_new

    def tune(self) -> dict[str, Any]:
        """Run one candidate. Returns the registry entry with `accepted` set."""
        with self._exclusive():
            return self._tune()

    def _tune(self) -> dict[str, Any]:
        self.reload()
        rows = self.store.rows()
        examples = export_sft(self.node, rows, holdout=self.holdout)
        if not examples:
            raise ValueError("no training examples left after removing guard/test near-duplicates")
        v = len(self.registry["versions"]) + 1
        art = self.trainer.train(examples, self.dir / f"v{v}")
        cur = self.registry["versions"][self.active - 1]["artifact"] if self.active else None
        before = self.guard.metrics(self.scorer(Path(cur) if cur else None))
        after = self.guard.metrics(self.scorer(Path(art)))
        ok = self.guard.accepts(before, after)
        entry = {"v": v, "artifact": str(art), "artifact_sha": _sha(Path(art)), "trainer": self.trainer.name,
                 "base_model": self.node.model, "adapter": self.node.adapter.kind,
                 "adapters_sha": _adapters_sha(), "train_data_sha": _json_sha(examples),
                 "guard_sha": self.guard.sha, "n_rows": len(rows), "n_examples": len(examples),
                 "accepted": ok, "guard_before": before, "guard_after": after, "ts": time.time()}
        self.reload()  # a CLI rollback may have happened while this run trained; keep it unless we accept
        self.registry["versions"].append(entry)
        if ok:
            self.registry["active"] = v
        self._save()
        return entry

    def rollback(self, version: int) -> None:
        self.reload()
        if version != 0 and not any(e["v"] == version and e["accepted"] for e in self.registry["versions"]):
            raise ValueError(f"version {version} is not an accepted version")
        self.registry["active"] = version
        self._save()


def lock_entry(tune_dir: str | Path) -> dict[str, Any] | None:
    """What slmesh.lock pins for a tuned node: base model, adapter, training-data, guard-set and artifact hashes."""
    p = Path(tune_dir) / "registry.json"
    if not p.exists():
        return None
    reg = json.loads(p.read_text())
    if not reg["active"]:
        return {"active": 0}
    e = reg["versions"][reg["active"] - 1]
    return {"active": e["v"], "base_model": e["base_model"], "adapter": e["adapter"],
            "adapters_sha": e["adapters_sha"], "train_data_sha": e["train_data_sha"],
            "guard_sha": e["guard_sha"], "artifact_sha": e["artifact_sha"], "trainer": e["trainer"]}


def build_tuner(cfg: dict[str, Any], base_dir: str | Path, mesh, need_trainer: bool = True) -> Tuner:
    """learn.tune: {node, dir, guard, holdout: [jsonl...], trainer: {type, ...}, min_new, tol}.
    Needs learn.labels (the feedback log) too."""
    base_dir = Path(base_dir)
    learn = cfg.get("learn") or {}
    spec = learn.get("tune") if isinstance(learn, dict) else None
    if not spec:
        raise ValueError("config has no learn.tune section")
    if mesh.labels is None:
        raise ValueError("learn.tune needs learn.labels (the labelled-feedback log)")
    node = mesh.nodes.get(spec["node"])
    if node is None:
        raise ValueError(f"learn.tune.node '{spec['node']}' is not a node in this mesh")
    guard = Guard.from_jsonl(base_dir / spec["guard"], tol=float(spec.get("tol", 0.01)))
    holdout = [json.loads(l)["text"] for f in spec.get("holdout", [])
               for l in (base_dir / f).read_text().splitlines() if l.strip()]
    trainer = None
    if need_trainer:
        tspec = dict(spec.get("trainer") or {})
        kind = tspec.pop("type", None)
        if kind not in TRAINERS:
            raise ValueError(f"unknown trainer {kind!r}; installed: {sorted(TRAINERS) or 'none'}. "
                             "Real trainers are optional extras.")
        trainer = TRAINERS[kind](tspec)
    return Tuner(node, trainer, mesh.labels, trainer.make_scorer(node, guard) if trainer else None, guard,
                 base_dir / spec["dir"], min_new=int(spec.get("min_new", 50)), holdout=holdout)
