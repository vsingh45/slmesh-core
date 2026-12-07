"""CWE candidates with their official definitions, for CVE-to-CWE requests (block P2-CWE in research/PLAN.md).

The shortlist ranks CWE classes by TF-IDF cosine similarity between the vulnerability text and (half) a document per class, the name and MITRE
definition plus the descriptions of labelled CVEs, and (half) the closest single labelled CVE of the class. numpy only. Without labelled CVEs it is weak
(the right ID in the top 10 for 72 of 200 development CVEs, against 154 with them), so the node needs examples. The prompt is the one that was measured:
Cisco Foundation-sec 1.1 8B on 400 unused 2026 CVEs, 48.3% plain against 62.8% with definitions (that test ranked the shortlist with a
logistic-regression classifier trained on 2022-2024 CVEs; this numpy ranker is a different one, see docs/PHASE2.md)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

DEFINITIONS = Path(__file__).parent / "data" / "cwe.json"  # MITRE CWE 5.0 (name, description); CWE(TM) is a trademark of MITRE
_TOKEN = re.compile(r"[a-z0-9]+")
TAIL = "Ensure the last line of your response contains only the CWE ID."


def _tokens(text: str) -> list[str]:
    w = _TOKEN.findall(text.lower())
    return w + [a + " " + b for a, b in zip(w, w[1:])]


class CweShortlist:
    def __init__(self, examples: list[dict] | None = None, definitions: dict | None = None):
        """examples: rows with `description` and `cwe` (official labels). definitions: {id: {name, desc}}, default MITRE CWE."""
        self.defs = definitions if definitions is not None else json.loads(DEFINITIONS.read_text())
        docs: dict[str, list[str]] = {c: [d.get("name", ""), d.get("desc", "")] for c, d in self.defs.items()}
        for r in examples or []:
            docs.setdefault(r["cwe"], []).append(r["description"])
        self.ids = sorted(docs)
        counts = [Counter(_tokens(" ".join(docs[c]))) for c in self.ids]
        df = Counter(t for c in counts for t in c)
        self.vocab = {t: i for i, t in enumerate(t for t, n in df.items() if n >= (2 if len(self.ids) > 100 else 1))}
        self.idf = np.zeros(len(self.vocab))
        for t, i in self.vocab.items():
            self.idf[i] = np.log((1 + len(self.ids)) / (1 + df[t])) + 1
        self.matrix = np.stack([self._vector(c) for c in counts])
        self.rows = np.stack([self._vector(Counter(_tokens(r["description"]))) for r in examples]) if examples else None
        self.labels = [r["cwe"] for r in examples or []]

    def _vector(self, counts: Counter) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for t, n in counts.items():
            i = self.vocab.get(t)
            if i is not None:
                v[i] = 1 + np.log(n)
        v *= self.idf
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def top(self, text: str, k: int = 10) -> list[str]:
        q = self._vector(Counter(_tokens(text)))
        score = dict(zip(self.ids, 0.5 * (self.matrix @ q)))  # similarity to the class document (name, definition, examples)
        if self.rows is not None:  # and to the single closest labelled CVE of the class
            best: dict[str, float] = {}
            for sim, c in zip(self.rows @ q, self.labels):
                best[c] = max(best.get(c, 0.0), float(sim))
            for c, sim in best.items():
                score[c] += 0.5 * sim
        return sorted(score, key=score.get, reverse=True)[:k]

    def prompt(self, text: str, k: int = 10) -> str:
        lines = "\n".join(f"- {c} {self.defs.get(c, {}).get('name', '')}: {self.defs.get(c, {}).get('desc', '')[:250]}"
                          for c in self.top(text, k))
        return (f"Map this CVE description to one CWE.\n\nCVE description: {text}\n\n"
                "Candidate CWEs with their official definitions, most likely first:\n" + lines +
                "\nChoose the most specific candidate that fits the description; if none fits, give a better CWE. " + TAIL)
