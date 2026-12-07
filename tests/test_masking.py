import pytest

from slmesh.masking import mask
from slmesh.mesh import Mesh
from slmesh.nodes.adapters import PlainAnswer
from slmesh.nodes.base import Node
from slmesh.planner.base import FixedPlanner


@pytest.mark.parametrize("raw,secret", [
    ("write to jo.doe+x@mail.example.co.uk today", "jo.doe"),
    ("card 4111 1111 1111 1111 was charged", "4111 1111"),
    ("pay to GB82 WEST 1234 5698 7654 32 now", "WEST"),
    ("ssn 123-45-6789", "123-45"),
    ("call (312) 555-0188 or +447911123456", "555-0188"),
    ("my account number is 00123 please", "00123"),
    ("ref 9988776655", "9988776655"),
    ("my name is Priya Raman and I need help", "Priya"),
])
def test_planted_details_are_removed(raw, secret):
    assert secret not in mask(raw)


@pytest.mark.parametrize("text", [
    "CVE-2026-113142 in Google Chrome prior to 156.0.8078.47",
    "CWE-79 and CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
    "I paid 250.00 on 2026-12-07 at 10:45",
    "Dear Sir, where is my card?",
])
def test_ordinary_text_is_untouched(text):
    assert mask(text) == text


def test_mesh_never_shows_a_node_or_log_the_raw_text(tmp_path):
    class Rec:
        seen: list = []

        def chat(self, *a, **k):
            self.seen.append(repr((a, k)))
            raise RuntimeError("stop here")

    mesh = Mesh(nodes={}, planner=FixedPlanner("small"), log_path=tmp_path / "log.jsonl", mask=True, post=[])
    trace, ctx = mesh.run("mail me at a.b@c.org about card 4111111111111111")
    logged = (tmp_path / "log.jsonl").read_text()
    for secret in ("a.b@c.org", "4111111111111111"):
        assert secret not in logged and secret not in ctx.user_text and secret not in trace.input
    msg = PlainAnswer().format(None, ctx)[0]["content"]
    assert "[EMAIL]" in msg and "[CARD]" in msg
    assert trace.to_dict()["shape"] == "route"


def test_mesh_file_turns_masking_on(tmp_path):
    from slmesh.config import build_mesh
    assert build_mesh({"mask": True}, tmp_path).mask and not build_mesh({}, tmp_path).mask


def test_auto_task_saves_only_masked_examples(tmp_path):
    from slmesh.autorun import task
    rows = [{"text": f"mail bob{i}@example.com about {i}", "label": "x"} for i in range(3)]
    assert all("@" not in r["text"] for r in task._masked({"mask": True}, rows))
    assert task._masked({}, rows) == rows
