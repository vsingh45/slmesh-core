"""scripts/route_check.py: the scoring of a routing run, and the shape of the shipped test file."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("route_check", ROOT / "scripts" / "route_check.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


def test_score_counts_security_node_visits_per_class():
    rows = [{"expect": "security", "reached": ["classify", "security"]}, {"expect": "security", "reached": ["classify"]},
            {"expect": "other", "reached": ["classify"]}, {"expect": "other", "reached": ["classify", "security"]}]
    s = rc.score(rows)
    assert (s["security_sent_to_cisco"], s["other_sent_to_cisco"], s["route_accuracy"]) == (1, 1, 0.5)


def test_shipped_test_file_has_22_and_22_unique_messages():
    rows = [json.loads(line) for line in open(ROOT / "examples" / "security-routing" / "routing_test_questions.jsonl")]
    assert len(rows) == 44 and len({r["id"] for r in rows}) == 44 and len({r["text"] for r in rows}) == 44
    assert sum(r["expect"] == "security" for r in rows) == 22 and sum(r["expect"] == "other" for r in rows) == 22
