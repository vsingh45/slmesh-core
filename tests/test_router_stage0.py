"""M2 stage 0 plumbing: the fold assignment matches the registration, caching resumes, and the gate is applied as registered."""
import json
import sys
from pathlib import Path

import pytest

RESEARCH = Path(__file__).resolve().parent.parent / "research"
sys.path.insert(0, str(RESEARCH))
import router_stage0_m2 as s0  # noqa: E402

RAW = RESEARCH / "data" / "banking77" / "raw" / "train.csv"


@pytest.mark.skipif(not RAW.exists(), reason="Banking77 raw data not present")
def test_messages_match_the_registered_folds():
    msgs = s0.load_messages()
    spec = json.loads(s0.FOLDS.read_text())
    assert len(msgs) == sum(f["n_train_file"] + f["n_test_file"] for f in spec["folds"]) == 13078
    for f in spec["folds"]:
        mine = [m for m in msgs if m["fold"] == f["fold"]]
        assert sum(m["split"] == "train" for m in mine) == f["n_train_file"]
        assert sum(m["split"] == "test" for m in mine) == f["n_test_file"]
        assert {m["intent"] for m in mine if m["label"] == "scam"} == set(f["security_intents"])
    assert len({m["key"] for m in msgs}) == len(msgs)


class FakeTrainer:
    adapter_file = "adapters.safetensors"
    completions = {"security": "security", "other": "other"}
    trained_on: list = []
    scored = 0

    def train(self, examples, out_dir):
        type(self).trained_on = examples
        (Path(out_dir) / "adapter").mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "adapter" / self.adapter_file).write_text("x")
        return Path(out_dir) / "adapter"

    def score_multiclass(self, items, adapter):
        type(self).scored += len(items)
        return [{"security": 0.9 if "stolen" in it[-1]["content"] else 0.1, "other": 0.0} for it in items]


def fake_msgs(n_per_fold=400):
    msgs = []
    for f in range(6):
        for i in range(n_per_fold):
            scam = i % 10 == 0
            msgs.append({"key": f"train:{f}-{i}", "split": "train" if i % 4 else "test", "fold": f, "intent": f"i{f}",
                         "label": "scam" if scam else "benign", "text": f"my card was stolen {f}-{i}" if scam else f"hello {f}-{i}"})
    return msgs


def test_train_uses_only_other_folds_and_resumes(tmp_path):
    msgs = fake_msgs()
    adapter = s0.train_fold(2, msgs, tmp_path, FakeTrainer)
    used = {json.dumps(e["messages"][-1]["content"]) for e in FakeTrainer.trained_on}
    other = {json.dumps(m["text"]) for m in msgs if m["split"] == "train" and m["fold"] != 2}
    held = {json.dumps(m["text"]) for m in msgs if m["fold"] == 2}
    assert used == other and not (used & held)         # never trained on fold 2's intents, nor on any test-file message
    assert FakeTrainer.trained_on[0]["messages"][0]["role"] == "system"
    FakeTrainer.trained_on = []
    assert s0.train_fold(2, msgs, tmp_path, FakeTrainer) == adapter and FakeTrainer.trained_on == []   # resumed, not retrained


def test_scoring_resumes_from_chunk_cache(tmp_path):
    msgs = fake_msgs()
    (tmp_path / "fold1").mkdir()
    ad = tmp_path / "fold1" / "adapter"
    first = s0.score_fold(1, msgs, ad, tmp_path, FakeTrainer)
    assert len(first) == 400 and first[0] == 0.9
    FakeTrainer.scored = 0
    assert s0.score_fold(1, msgs, ad, tmp_path, FakeTrainer) == first and FakeTrainer.scored == 0
    cache = tmp_path / "fold1" / "scores.jsonl"
    lines = cache.read_text().splitlines()
    cache.write_text(lines[0] + "\n")                  # a crash after the first chunk of 300
    assert s0.score_fold(1, msgs, ad, tmp_path, FakeTrainer) == first and FakeTrainer.scored == 100


def test_big_answers_resume(tmp_path):
    msgs = fake_msgs(5)
    calls = []

    def ask(t):
        calls.append(t)
        return "other"
    assert len(s0.big_answers(msgs, tmp_path, ask)) == 30 and len(calls) == 30
    (tmp_path / "big.jsonl").write_text("".join((tmp_path / "big.jsonl").read_text().splitlines(True)[:10]))
    calls.clear()
    assert len(s0.big_answers(msgs, tmp_path, ask)) == 30 and len(calls) == 20


def _table(small_right, big_right, n=120):
    msgs = fake_msgs(n)  # n messages in each of the 6 folds
    p = {m["key"]: (0.9 if (m["label"] == "scam") == small_right(m) else 0.1) for m in msgs}
    raw = ["security" if (m["label"] == "scam") == big_right(m) else "other" for m in msgs]
    return s0.build_table(msgs, p, raw, lambda r: {"security": "scam", "other": "benign"}.get(r))


def test_gate_fails_when_one_route_is_always_best_and_passes_with_complementary_routes():
    # small right on everything, big wrong on everything that is benign: no headroom
    t = _table(lambda m: True, lambda m: m["label"] == "scam")
    ev = s0.evaluate(t)
    assert ev["pooled"]["headroom"] == pytest.approx(0.0, abs=1e-9) and not ev["gate"]["pass"]
    # each route is right on a different half of the messages: the oracle beats both by a wide margin
    t = _table(lambda m: int(m["key"].split("-")[-1]) % 2 == 0, lambda m: int(m["key"].split("-")[-1]) % 2 == 1)
    ev = s0.evaluate(t)
    assert ev["pooled"]["headroom"] > 0.1 and ev["folds_with_headroom"] == 6 and ev["gate"]["pass"]


def test_gate_needs_four_folds_not_just_a_good_pool():
    t = _table(lambda m: int(m["key"].split("-")[-1]) % 2 == 0, lambda m: int(m["key"].split("-")[-1]) % 2 == 1)
    for r in t:                                  # make folds 0-2 have no headroom: both routes agree and are right
        if r["fold"] < 3:
            r["routes"]["small"]["verdict"] = r["routes"]["big"]["verdict"] = r["label"]
    ev = s0.evaluate(t)
    assert ev["folds_with_headroom"] == 3 and not ev["gate"]["pass"]


def test_build_table_rejects_misaligned_answers():
    with pytest.raises(ValueError):
        s0.build_table(fake_msgs(2), {}, ["other"], lambda r: None)
