"""Block L16 scripts (research/l16_data.py, l16_answers.py, l16_analyse.py): templates, the CVE filter, sampling, the registered model
matrix, resumable answers, scoring, the bootstrap and the pass labels. No model is run and nothing is downloaded."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import l16_analyse as AN  # noqa: E402
import l16_answers as A  # noqa: E402
import l16_data as D  # noqa: E402

have_data = pytest.mark.skipif(not (D.DATA / "cti-mcq.tsv").exists(), reason="CTIBench files not downloaded")


def nvd(cwes=("CWE-79",), wtype="Primary", vector="CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", desc="A flaw.", lang="en"):
    c = {"id": "CVE-2026-1", "published": "2026-03-04T10:00:00.000", "descriptions": [{"lang": lang, "value": desc}],
         "weaknesses": [{"source": "nvd@nist.gov", "type": wtype, "description": [{"lang": "en", "value": w} for w in cwes]}],
         "metrics": {"cvssMetricV31": [{"type": "Primary", "cvssData": {"vectorString": vector}}]} if vector else {}}
    return {"cve": c}


@have_data
def test_templates_reproduce_the_datasets_own_prompts():
    mcq = D.load_tsv("cti-mcq")[0]
    assert D.mcq_prompt(mcq["Question"], [mcq[f"Option {x}"] for x in "ABCD"]) == mcq["Prompt"]
    for name in ("cti-rcm", "cti-vsp"):
        row = D.load_tsv(name)[0]
        assert D.cve_prompt(row["Prompt"], row["Description"]) == row["Prompt"]


@have_data
def test_item_counts_match_the_published_files():
    assert [len(A.items_for(t)) for t in ("mcq", "rcm", "rcm2021", "vsp")] == [2500, 1000, 1000, 1000]
    assert A.items_for("mcq")[0]["gt"] == "B" and A.items_for("rcm")[0]["gt"] == "CWE-416"


def test_cve_filter_follows_the_registered_rule():
    assert D.keep_cve(nvd())["cwe"] == "CWE-79"
    assert D.keep_cve(nvd(cwes=("CWE-79", "CWE-89"))) is None                     # two distinct weaknesses
    assert D.keep_cve(nvd(cwes=("NVD-CWE-Other",))) is None and D.keep_cve(nvd(cwes=("NVD-CWE-noinfo",))) is None
    assert D.keep_cve(nvd(cwes=("CWE-79", "NVD-CWE-Other")))["cwe"] == "CWE-79"    # one specific weakness is enough
    assert D.keep_cve(nvd(wtype="Secondary")) is None
    assert D.keep_cve(nvd(vector=None)) is None and D.keep_cve(nvd(vector="CVSS:4.0/AV:N")) is None
    assert D.keep_cve(nvd(desc="** REJECT ** DO NOT USE")) is None and D.keep_cve(nvd(lang="es")) is None
    assert D.keep_cve(nvd(desc="  spaced \n out  "))["description"] == "spaced out"


def test_weeks_cover_the_registered_windows_without_overlap():
    w = D.weeks(*D.FRESH_RANGE)
    assert len(w) == 48 and w[0] == (dt.date(2026, 1, 1), dt.date(2026, 1, 7)) and w[-1][1] == dt.date(2026, 11, 30)
    assert all(b[0] == a[1] + dt.timedelta(days=1) for a, b in zip(w, w[1:]))
    assert len(D.weeks(*D.TRAIN_RANGE)) == 157


def test_weekly_sampling_is_even_reproducible_and_cut_to_the_target():
    by_week = {f"w{i:02d}": [{"id": f"CVE-{i}-{j}"} for j in range(30)] for i in range(10)}
    a = D.sample_weekly(by_week, 25, seed=0)
    assert a == D.sample_weekly(by_week, 25, seed=0) and len(a) == 25 and a != D.sample_weekly(by_week, 25, seed=1)
    full = D.sample_weekly(by_week, 100)
    assert len(full) == 100 and max(sum(r["id"].startswith(f"CVE-{i}-") for r in full) for i in range(10)) == 10   # 10 per week
    thin = D.sample_weekly({"a": [{"id": "x"}], "b": []}, 10)
    assert thin == [{"id": "x"}]                                                  # a shortfall is reported by the builder, not filled


def test_registered_model_matrix_and_token_limits():
    assert set(A.MATRIX["qwen"]) == {"mcq", "mmlu_heldout", "rcm", "rcm2021", "fresh_rcm"}
    assert set(A.MATRIX["cisco"]) == set(A.MATRIX["llama"]) == set(A.ALL_TASKS) and len(A.ALL_TASKS) == 7
    assert A.MAX_TOKENS["mcq"] == 16 and A.MAX_TOKENS["rcm"] == 512 and A.MAX_TOKENS["vsp"] == 640
    with pytest.raises(SystemExit):
        A.main("qwen", ["vsp"])                                                   # Qwen is not registered for the severity task
    with pytest.raises(SystemExit):
        A.main("gpt", [])


def test_answers_are_cached_and_a_resume_does_not_ask_twice(tmp_path):
    items = [{"id": f"i{k}", "prompt": f"p{k}", "gt": "A"} for k in range(5)]
    asked = []

    def ask(prompt, max_tokens):
        asked.append(prompt)
        if prompt == "p3" and len(asked) == 4:
            raise KeyboardInterrupt
        return f"ans-{prompt}", False
    f = tmp_path / "m_t.jsonl"
    with pytest.raises(KeyboardInterrupt):
        A.run_task(items, f, ask, 16)
    assert len(f.read_text().splitlines()) == 3
    got = A.run_task(items, f, ask, 16)
    assert asked == ["p0", "p1", "p2", "p3", "p3", "p4"] and set(got) == {f"i{k}" for k in range(5)}
    assert A.run_task(items, f, ask, 16) == got and len(asked) == 6


def test_scoring_per_task():
    assert AN.score_item("mcq", "I think B\nB", "B") == 1.0 and AN.score_item("mcq", "C", "B") == 0.0
    assert AN.score_item("rcm", "...so\nCWE-416", "CWE-416") == 1.0 and AN.score_item("rcm", "CWE-79", "CWE-416") == 0.0
    truth = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
    assert AN.score_item("vsp", "x\n" + truth, truth) == (0.0, 1.0, True)
    assert AN.score_item("vsp", "no vector", truth) == (10.0, 0.0, False)
    assert AN.score_item("vsp", "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N", truth)[0] == pytest.approx(0.7)


def test_bootstrap_is_seeded_and_brackets_the_mean():
    d = np.array([1.0] * 30 + [0.0] * 60 + [-1.0] * 10)
    a, b = AN.bootstrap(d, 2000), AN.bootstrap(d, 2000)
    assert a == b and a["ci95"][0] < a["mean"] < a["ci95"][1] and a["mean"] == pytest.approx(0.2)


def test_pass_labels_follow_the_registered_rule():
    rng = np.random.default_rng(0)
    win = np.zeros(2500)
    win[:150], win[150:175] = 1, -1                                               # +5.0 points
    assert AN.task_verdict(win)["passed"] and AN.task_verdict(win)["label"] == "pass"
    tie = np.zeros(2500)
    tie[:125], tie[125:250] = 1, -1                                               # no difference, well powered
    r = AN.task_verdict(tie)
    assert not r["passed"] and r["label"] == "no edge of 3 points"
    small = np.zeros(200)
    small[:30], small[30:60] = 1, -1                                              # models disagree on 30%, only 200 items
    r = AN.task_verdict(small)
    assert not r["passed"] and r["label"] == "inconclusive"                      # too few items to tell
    agree = np.zeros(200)
    agree[:3] = 1                                                                 # almost never disagree: a 3-point gain cannot hide
    assert AN.task_verdict(agree)["label"] == "no edge of 3 points"
    thin = np.zeros(2500)
    thin[:40], thin[40:45] = 1, -1                                                # +1.4: significant but under +0.02
    r = AN.task_verdict(thin)
    assert r["ci95"][0] > 0 and not r["passed"]
    assert len(rng.integers(0, 2, 3)) == 3


def test_stage_one_decision_stops_when_v1_fails():
    ok, bad = {"mcq": {"passed": True}, "rcm_pooled": {"passed": True}}, {"mcq": {"passed": True}, "rcm_pooled": {"passed": False}}
    d = AN.decide(bad, ok, {"met": True})
    assert d["V1"] is False and "stops" in d["stage1_decision"] and d["verdict_so_far"] == "not shown"
    d = AN.decide(ok, ok, {"met": False})
    assert d["V1"] and d["V2"] and not d["C"] and d["verdict_so_far"] == "not shown" and "overlap" in d["stage1_decision"]
    d = AN.decide(ok, ok, {"met": True})
    assert d["verdict_so_far"].startswith("models part passes")


def test_cutoff_check_can_only_make_mcq_harder_to_pass():
    yes, no = {"passed": True}, {"passed": False}
    good = {"mcq": yes, "rcm_pooled": yes, "mcq_cutoff_check": yes}
    assert AN.decide(good, good, {"met": True})["V1"]
    assert not AN.decide({**good, "mcq_cutoff_check": no}, good, {"met": True})["V1"]
    assert not AN.decide({**good, "mcq": no}, good, {"met": True})["V1"]      # a pass in the check alone does not rescue MCQ
    assert not AN.decide(good, {**good, "mcq_cutoff_check": no}, {"met": True})["V2"]


def test_cutoff_replies_replace_only_cut_off_items(tmp_path, monkeypatch):
    items = [{"id": f"mcq:{k}", "prompt": "p", "gt": "B"} for k in range(3)]
    monkeypatch.setattr(A, "WORK", tmp_path)
    monkeypatch.setattr(A, "items_for", lambda task: items)
    import l16_cutoff as CUT

    def write(name, rows):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    write("m_mcq.jsonl", [{"id": "mcq:0", "raw": "B", "truncated": False}, {"id": "mcq:1", "raw": "To answer", "truncated": True},
                          {"id": "mcq:2", "raw": "A good", "truncated": True}])
    assert [it["id"] for it in CUT.cut_items("m")] == ["mcq:1", "mcq:2"]
    first = {it["id"]: AN.score_item("mcq", r, "B") for it, r in zip(items, ("B", "To answer", "A good"))}
    write("m_mcq_cut.jsonl", [{"id": "mcq:1", "raw": "...\nB", "truncated": False}])
    with pytest.raises(SystemExit):
        AN.with_cutoff_check("m", first, items)                                  # one cut-off item still unanswered
    write("m_mcq_cut.jsonl", [{"id": "mcq:1", "raw": "...\nB", "truncated": False}, {"id": "mcq:2", "raw": "...\nC", "truncated": False}])
    assert AN.with_cutoff_check("m", first, items) == {"mcq:0": 1.0, "mcq:1": 1.0, "mcq:2": 0.0}
    write("m_mcq.jsonl", [{"id": "mcq:0", "raw": "B", "truncated": False}])
    with pytest.raises(SystemExit):
        CUT.cut_items("m")                                                       # registered answers incomplete
