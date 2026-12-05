"""Examples for `slmesh auto`: reading them, scoring an answer against them, and the fixed-seed split.

Routing mode (read_route_examples) needs only {"text", "domain"}, as JSONL or CSV with a `text,domain` header.

Advanced mode: one JSON object per line: {"text": ..., "answer": ... (or "label": ...), "domain": "security" | "general" | ..., "task": ...,
"metric": "label" (default) | "letter" | "cwe" | "exact"}. `domain` says which specialist, if any, the request belongs to.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..learn.guard import JACCARD, MIN_SIZE, jaccard, token_set
from ..nodes.adapters import _answer_cwe, _answer_letter
from ..nodes.base import extract_json, strip_think

METRICS = ("label", "letter", "cwe", "exact")
FRACTIONS = {"dev": 0.10, "guard": 0.15, "test": 0.15}  # the rest is train
# a line or sentence found in more than this many of the texts (the larger of the two) is shared prompt wording, not content
COMMON_COUNT, COMMON_SHARE = 20, 0.02
_SEGMENT = re.compile(r"\n+|(?<=[.?!:])\s+")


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


def _route_records(path: Path):
    """(line number, record or None, problem or None) for every data line of a .csv or .jsonl file."""
    kind = path.suffix.lower()
    if kind not in (".csv", ".jsonl"):
        raise ValueError(f"{path}: the examples file must end in .csv (header: text,domain) or .jsonl")
    try:
        content = path.read_text(encoding="utf-8-sig")  # -sig: spreadsheet exports often start with a byte-order mark
    except FileNotFoundError:
        raise ValueError(f"{path}: no such file") from None
    except UnicodeDecodeError as e:
        raise ValueError(f"{path}: not UTF-8 text ({e.reason} at byte {e.start}); save it as UTF-8") from None
    if kind == ".csv":
        reader = csv.DictReader(content.splitlines(keepends=True))
        try:
            names = {(f or "").strip().lower(): f for f in reader.fieldnames or []}
            if "text" not in names or "domain" not in names:
                raise ValueError(f"{path}: the first line must name the columns `text` and `domain`; found {reader.fieldnames}")
            for r in reader:
                if None in r:
                    yield reader.line_num, None, "more values than columns (put quotes around a text that contains commas)"
                else:
                    yield reader.line_num, {"text": r[names["text"]], "domain": r[names["domain"]]}, None
        except csv.Error as e:
            raise ValueError(f"{path}, line {reader.line_num}: {e}") from None
    else:
        for n, line in enumerate(content.split("\n"), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                yield n, None, f"not valid JSON ({e.msg})"
                continue
            if not isinstance(r, dict):
                yield n, None, "each line must be an object like {\"text\": ..., \"domain\": ...}"
            else:
                yield n, r, None


def route_row(text: str, domain: str) -> dict[str, Any]:
    return {"id": item_id(text), "text": text, "domain": domain}


def read_route_examples(path: str | Path, show: int = 10) -> tuple[list[dict[str, Any]], list[str]]:
    """Routing examples and notes. Domains are lower-cased. The last row for a repeated text wins (noted if the domain differs).
    Raises ValueError that lists every bad line (the first `show` of them)."""
    out: dict[str, dict] = {}
    bad, repeated, conflicts = [], 0, []
    for n, r, why in _route_records(Path(path)):
        if why is None:
            text, domain = r.get("text"), r.get("domain")
            if not isinstance(text, str) or not text.strip():
                why = "no `text`"
            elif not isinstance(domain, str) or not domain.strip():
                why = "no `domain` (use `general` for requests no specialist should get)"
        if why is not None:
            bad.append(f"line {n}: {why}")
            continue
        row = route_row(text.strip(), domain.strip().lower())
        old = out.get(row["id"])
        if old is not None:
            repeated += 1
            if old["domain"] != row["domain"]:
                conflicts.append(f"line {n} ({old['domain']} -> {row['domain']})")
        out[row["id"]] = row
    if bad:
        more = f"; and {len(bad) - show} more" if len(bad) > show else ""
        raise ValueError(f"{path}: {len(bad)} bad line(s): " + "; ".join(bad[:show]) + more)
    if not out:
        raise ValueError(f"{path}: no examples")
    notes = []
    if repeated:
        notes.append(f"{repeated} repeated text(s) counted once")
    if conflicts:
        notes.append(f"{len(conflicts)} text(s) have two different domains, the last one is used: " + ", ".join(conflicts[:5]))
    return list(out.values()), notes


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


def _segments(text: str) -> list[frozenset[str]]:
    return [t for t in map(token_set, _SEGMENT.split(text)) if t]


class HeldOut:
    """Is a text a near-duplicate of a held-out one? As `NearDup`, but requests that share a long prompt template are not copies of each
    other: the whole texts must be alike (Jaccard >= 0.8) and so must what is left after dropping the lines and sentences that many
    texts of `corpus` share."""

    def __init__(self, held: Sequence[str], corpus: Sequence[str], threshold: float = JACCARD):
        count = Counter(seg for text in corpus for seg in set(_segments(text)))
        limit = max(COMMON_COUNT, COMMON_SHARE * len(corpus))
        self.common = frozenset(seg for seg, c in count.items() if c > limit)
        self.sets = [self._sets(t) for t in held]
        self.threshold = threshold

    def _sets(self, text: str) -> tuple[frozenset[str], frozenset[str]]:
        full = token_set(text)
        own = frozenset().union(*[seg for seg in _segments(text) if seg not in self.common])
        return full, own or full

    def __call__(self, text: str) -> bool:
        full, own = self._sets(text)
        return any(jaccard(full, f) >= self.threshold and jaccard(own, o) >= self.threshold for f, o in self.sets)


def _interleave(rows: list[dict], key: str) -> list[dict]:
    """Reorder (keeping the order within each value of `key`) so that every slice holds each value in about its overall share."""
    total, seen = Counter(r[key] for r in rows), Counter()
    place = []
    for r in rows:
        place.append((seen[r[key]] + 0.5) / total[r[key]])
        seen[r[key]] += 1
    return [rows[i] for i in sorted(range(len(rows)), key=place.__getitem__)]


def split(rows: Sequence[Mapping[str, Any]], seed: int = 0, min_guard: int = MIN_SIZE,
          stratify: str | None = None) -> dict[str, list[dict]]:
    """train / dev / guard / test. Guard and test come out first and train and dev lose anything near-duplicate (Jaccard >= 0.8) to them.
    `stratify` names a field (routing mode: "domain") whose values every part should hold in about their overall share."""
    rs = [dict(r) for r in rows]
    random.Random(seed).shuffle(rs)
    if stratify:
        rs = _interleave(rs, stratify)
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
    held = HeldOut([r["text"] for r in out["guard"] + out["test"]], [r["text"] for r in rs])
    out["train"] = [r for r in rs[i:] if not held(r["text"])]
    out["dev"] = [r for r in out["dev"] if not held(r["text"])]
    return out


def for_guard(rid: str, share: float) -> bool:
    """Whether a feedback row is kept for the guard set. Decided by the text alone, so a text never moves between guard and training."""
    return int(rid, 16) % 1000 < share * 1000


def merge_feedback(sp: Mapping[str, list[dict]], path: str | Path, guard_share: float = 0.0) -> dict[str, list[dict]]:
    """A copy of the split with the feedback rows in `path` added. None is added if it is near-duplicate to a guard or test row of the
    split. `guard_share` of the texts go to guard (marked `feedback`), so a router that has learnt from feedback can show it; the rest go
    to train. Train and dev lose anything near-duplicate to a row added to guard."""
    sp = dict(sp)
    corpus = [r["text"] for part in sp.values() for r in part]
    held = HeldOut([r["text"] for r in sp["guard"] + sp["test"]], corpus)
    latest: dict[str, dict] = {}
    for line in Path(path).read_text().split("\n") if Path(path).exists() else []:
        if not line.strip():
            continue
        r = json.loads(line)
        if not held(r["text"]):
            latest[r["id"]] = r  # the latest answer for a text wins
    judged = [{**r, "feedback": True} for r in latest.values() if for_guard(r["id"], guard_share)]
    kept_back = {r["id"] for r in judged}
    train = {r["id"]: r for r in sp["train"]}
    train.update((i, r) for i, r in latest.items() if i not in kept_back)
    sp["train"] = list(train.values())
    if judged:
        near = HeldOut([r["text"] for r in judged], corpus + [r["text"] for r in latest.values()])
        sp["guard"] = list(sp["guard"]) + judged
        for k in ("train", "dev"):
            sp[k] = [r for r in sp[k] if r["id"] not in kept_back and not near(r["text"])]
    return sp
