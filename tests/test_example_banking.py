"""The shipped example task (S1) loads and answers with numpy only, and its guard is valid."""
from pathlib import Path

from slmesh.config import load_mesh
from slmesh.learn.guard import Guard

EX = Path(__file__).resolve().parent.parent / "examples" / "banking-security"


def test_example_works_out_of_the_box():
    mesh = load_mesh(EX / "mesh.yaml")
    assert mesh.auto is None  # self-training is off by default
    assert mesh.run("I think someone has stolen my card")[0].verdict == "scam"
    assert mesh.run("What exchange rate do you use?")[0].verdict == "benign"


def test_example_guard_is_a_valid_guard():
    g = Guard.from_jsonl(EX / "guard.jsonl")
    assert len(g.items) == 100 and 0 < g.pos < 100
