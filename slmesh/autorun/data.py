"""Examples for `slmesh auto`: reading them, scoring an answer against them, and the fixed-seed split.

One JSON object per line: {"text": ..., "answer": ... (or "label": ...), "domain": "security" | "general" | ..., "task": ...,
"metric": "label" (default) | "letter" | "cwe" | "exact"}. `domain` says which specialist, if any, the request belongs to.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..learn.guard import MIN_SIZE, NearDup
from ..nodes.adapters import _answer_cwe, _answer_letter
from ..nodes.base import extract_json, strip_think

METRICS = ("label", "letter", "cwe", "exact")
FRACTIONS = {"dev": 0.10, "guard": 0.15, "test": 0.15}  # the rest is train


def item_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def normalise_row(r: Mapping[str, Any]) -> dict[str, Any]:
    text = str(r.get("text") or "").strip()
    answer = str(r.get("answer", r.get("label", "")) or "").strip()
    if not text or not answer:
        raise ValueError("every example needs `text` and `answer` (or `label`)")
    metric = r.get("metric", "label")
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; use one of {METRICS}")
    domain = str(r.get("domain") or "general")
    return {"id": item_id(text), "text": text, "answer": answer, "domain": domain, "task": str(r.get("task") or domain), "metric": metric}


def read_examples(path: str | Path) -> list[dict[str, Any]]:
    """Read, check and de-duplicate (the last row for a text wins)."""
    out: dict[str, dict] = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = normalise_row(json.loads(line))
        except (ValueError, json.JSONDecodeError) as e:
            raise ValueError(f"{path}, line {n}: {e}") from None
        out[row["id"]] = row
    return list(out.values())


def _plain(s: str) -> str:
    return s.strip().strip("\"'`*. ").lower()


def extract_answer(raw: str, metric: str) -> str | None:
    """The answer a model gave, in the comparable form of `metric`; None if there is none."""
    text = strip_think(raw or "")
    if not text:
        return None
    if metric == "letter":
        return _answer_letter(text)
    if metric == "cwe":
        return _answer_cwe(text)
    if metric == "exact":
        return text.strip()
    obj = extract_json(text)
    if obj:
        for k in ("answer", "label", "verdict"):
            if obj.get(k):
                return _plain(str(obj[k]))
    return _plain(text.splitlines()[-1])


def is_correct(output: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    """`output` is a node's parsed output; judge adapters give `label`, the `answer` adapter gives raw text."""
    got = output.get("answer", output.get("label"))
    if got is None:
        return False
    want = extract_answer(row["answer"], row["metric"]) if row["metric"] in ("cwe", "letter") else row["answer"]
    have = extract_answer(str(got), row["metric"])
    if have is None or want is None:
        return False
    return have == (_plain(want) if row["metric"] == "label" else want.strip())


def split(rows: Sequence[Mapping[str, Any]], seed: int = 0, min_guard: int = MIN_SIZE) -> dict[str, list[dict]]:
    """train / dev / guard / test. Guard and test come out first and train and dev lose anything near-duplicate (Jaccard >= 0.8) to them."""
    rs = [dict(r) for r in rows]
    random.Random(seed).shuffle(rs)
    n = len(rs)
    size = {k: int(n * f) for k, f in FRACTIONS.items()}
    size["guard"] = max(size["guard"], min_guard)
    need = int(round(min_guard / FRACTIONS["guard"]))
    if n < need:
        raise ValueError(f"{n} examples are too few: at least {need} are needed so the guard set has {min_guard} items")
    out, i = {}, 0
    for k in ("guard", "test", "dev"):
        out[k] = rs[i:i + size[k]]
        i += size[k]
    held = NearDup([r["text"] for r in out["guard"] + out["test"]])
    out["train"] = [r for r in rs[i:] if not held(r["text"])]
    out["dev"] = [r for r in out["dev"] if not held(r["text"])]
    return out
