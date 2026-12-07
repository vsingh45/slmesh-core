"""The CWE settings of the generic shortlist (slmesh/shortlist.py), kept for `adapter: security_cwe` with `cwe_examples` (blocks P2-CWE and
P2-CWE2 in research/PLAN.md). The prompt is the one that was measured; do not change its wording."""
from __future__ import annotations

import json
from pathlib import Path

from .shortlist import LabelShortlist

DEFINITIONS = Path(__file__).parent / "data" / "cwe.json"  # MITRE CWE 5.0 (name, description); CWE(TM) is a trademark of MITRE
TEMPLATE = ("Map this CVE description to one CWE.\n\nCVE description: {text}\n\n"
            "Candidate CWEs with their official definitions, most likely first:\n{candidates}\n"
            "Choose the most specific candidate that fits the description; if none fits, give a better CWE. "
            "Ensure the last line of your response contains only the CWE ID.")


class CweShortlist(LabelShortlist):
    def __init__(self, examples: list[dict] | None = None, definitions: dict | None = None):
        """examples: rows with `description` and `cwe` (official labels)."""
        super().__init__([{"text": r["description"], "label": r["cwe"]} for r in examples or []] or None,
                         definitions if definitions is not None else json.loads(DEFINITIONS.read_text()), TEMPLATE)
