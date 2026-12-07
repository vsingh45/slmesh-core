"""The COOPERATE shape: a cheap ranker shortlists labels, a language model chooses among them. Nothing here is about any one domain;
the labels, their names and definitions, the labelled examples and the wording all come from the mesh.

The ranker scores each label by TF-IDF cosine similarity of the request to (half) a document per label, its name, definition and example texts,
and (half) the closest single example of that label. numpy only."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
TEMPLATE = ("Choose one label for this text.\n\nText: {text}\n\nCandidate labels with their definitions, most likely first:\n{candidates}\n"
            "Choose the label that fits the text best. Ensure the last line of your response contains only the label.")


def _tokens(text: str) -> list[str]:
    w = _TOKEN.findall(text.lower())
    return w + [a + " " + b for a, b in zip(w, w[1:])]


class LabelShortlist:
    def __init__(self, examples: list[dict] | None = None, definitions: dict | None = None, template: str = TEMPLATE,
                 k: int = 10, max_desc: int = 250, rank: bool = True):
        """examples: rows {text, label}. definitions: {label: {name, desc}}; labels seen only in examples have no definition."""
        self.defs, self.template, self.k, self.max_desc, self.rank = definitions or {}, template, k, max_desc, rank
        docs: dict[str, list[str]] = {c: [d.get("name", ""), d.get("desc", "")] for c, d in self.defs.items()}
        for r in examples or []:
            docs.setdefault(r["label"], []).append(r["text"])
        if not docs:
            raise ValueError("a shortlist needs labelled examples or label definitions")
        self.ids = sorted(docs)
        counts = [Counter(_tokens(" ".join(docs[c]))) for c in self.ids]
        df = Counter(t for c in counts for t in c)
        self.vocab = {t: i for i, t in enumerate(t for t, n in df.items() if n >= (2 if len(self.ids) > 100 else 1))}
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = np.log((1 + len(self.ids)) / (1 + df[t])) + 1
        self.matrix = np.stack([self._vector(c) for c in counts])
        # the example vectors, sparse (row, column, value): a dense table would need rows x vocabulary floats
        parts = [self._sparse(Counter(_tokens(r["text"]))) for r in examples or []]
        self.labels = [r["label"] for r in examples or []]
        self.row = np.repeat(np.arange(len(parts)), [len(i) for i, _ in parts])
        self.col = np.concatenate([i for i, _ in parts]) if parts else np.empty(0, int)
        self.val = np.concatenate([v for _, v in parts]) if parts else np.empty(0)

    def _sparse(self, counts: Counter) -> tuple[np.ndarray, np.ndarray]:
        pairs = sorted((self.vocab[t], n) for t, n in counts.items() if t in self.vocab)
        idx = np.array([i for i, _ in pairs], dtype=int)
        v = (1 + np.log(np.array([n for _, n in pairs], dtype=float))) * self.idf[idx]
        norm = np.linalg.norm(v)
        return idx, v / norm if norm else v

    def _vector(self, counts: Counter) -> np.ndarray:
        idx, v = self._sparse(counts)
        out = np.zeros(len(self.vocab))
        out[idx] = v
        return out

    def top(self, text: str, k: int | None = None) -> list[str]:
        if not self.rank:  # no cooperation (ablation): every label, in alphabetical order
            return list(self.ids)
        q = self._vector(Counter(_tokens(text)))
        score = dict(zip(self.ids, 0.5 * (self.matrix @ q)))
        if self.labels:
            sims = np.bincount(self.row, weights=self.val * q[self.col], minlength=len(self.labels))
            best: dict[str, float] = {}
            for sim, c in zip(sims, self.labels):
                best[c] = max(best.get(c, 0.0), float(sim))
            for c, sim in best.items():
                score[c] += 0.5 * sim
        return sorted(score, key=score.get, reverse=True)[:k or self.k]

    def line(self, label: str) -> str:
        d = self.defs.get(label)
        if d is None and not self.defs:
            return f"- {label}"
        d = d or {}
        return f"- {label} {d.get('name', '')}: {d.get('desc', '')[:self.max_desc]}"

    def prompt(self, text: str, k: int | None = None) -> str:
        lines = "\n".join(self.line(c) for c in self.top(text, k))
        return self.template.replace("{candidates}", lines).replace("{text}", text)  # candidates first: the text is untrusted

    def pick(self, reply: str) -> str | None:
        """The known label named last in the reply (whole words only), or None."""
        found = [(m.start(), len(c), c) for c in self.ids
                 for m in re.finditer(rf"(?<![\w-]){re.escape(c)}(?![\w-])", reply, flags=re.I)]
        return max(found)[2] if found else None


def read_shortlist(spec: dict, base_dir: Path) -> LabelShortlist:
    """A node's `shortlist:` entry: {examples: x.jsonl, definitions: d.json, template: t.txt, k: 10}; paths relative to the mesh file."""
    unknown = set(spec) - {"examples", "definitions", "template", "k", "rank"}
    if unknown:
        raise ValueError(f"shortlist: unknown keys {sorted(unknown)}")
    rows = defs = None
    if spec.get("examples"):
        rows = [json.loads(line) for line in open(base_dir / spec["examples"]) if line.strip()]
    if spec.get("definitions"):
        defs = json.loads((base_dir / spec["definitions"]).read_text())
    template = (base_dir / spec["template"]).read_text().rstrip("\n") if spec.get("template") else TEMPLATE
    if "{text}" not in template or "{candidates}" not in template:
        raise ValueError("shortlist: the template needs {text} and {candidates}")
    return LabelShortlist(rows, defs, template, k=int(spec.get("k", 10)), rank=bool(spec.get("rank", True)))
