"""Block L13 (PLAN.md): diagnostic for the L12 gap between peft-lora and mlx-lora. Pre-registered; one run.
  ~/slmesh-work/venv-peft/bin/python research/peft_diagnose_l13.py
Reuses L12's data, hyperparameters and cached artifacts (~/slmesh-work/l12/). Adds ~/slmesh-work/l13/."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import peft_agreement_l12 as L  # noqa: E402

WORK13 = Path.home() / "slmesh-work" / "l13"


def main():
    WORK13.mkdir(parents=True, exist_ok=True)
    node = L.load_mesh(L.ROOT / "research" / "mesh.sms.tune.yaml").nodes["classify"]
    guard = L.Guard.from_jsonl(L.DATA / "smishing_guard_v1.jsonl")
    y = [lab for _, lab in guard.items]
    test_texts = [r["text"] for r in L.rd(L.DATA / "smishing_v0_test.jsonl")]
    rows = [{"text": r["text"], "label": r["label"], "source": "explicit"} for r in L.rd(L.DATA / "smishing_v0_train.jsonl")]
    examples = L.export_sft(node, rows, holdout=list(guard.texts) + test_texts)
    mlx = json.loads((L.WORK / "tuned_mlx.json").read_text())
    peft_l12 = json.loads((L.WORK / "tuned_peft.json").read_text())
    mkp = lambda **kw: L.PeftLoraTrainer({"model": L.BASE, "python": sys.executable, **L.HYPER, **kw})  # noqa: E731
    sc = {}

    def cached(name, fn):
        f = WORK13 / f"{name}.json"
        if not f.exists():
            f.write_text(json.dumps(fn()))
        return json.loads(f.read_text())

    t1 = mkp(device="cpu", dtype="float32")
    sc["D1"] = cached("D1", lambda: t1.score_texts(node, guard.texts, L.WORK / "peft" / "adapter"))
    for tag, kw in (("D2", {"dtype": "float32"}), ("D3", {"seed": 1})):
        tr = mkp(**kw)
        adapter = WORK13 / tag / "adapter"
        if not (adapter / tr.adapter_file).exists():
            tr.train(examples, WORK13 / tag)
        sc[tag] = cached(tag, lambda tr=tr, adapter=adapter: tr.score_texts(node, guard.texts, adapter))
    M = L.acc(mlx, y)
    out = {"mlx_acc_M": M, "l12_peft_acc": L.acc(peft_l12, y), "runs": {
        k: {"acc": L.acc(v, y), "logloss": L.logloss(v, y), "agreement_with_l12_mlx": L.agree(v, mlx),
            "agreement_with_l12_peft": L.agree(v, peft_l12)} for k, v in sc.items()}}
    out["verdicts"] = {"D1_ge_M_minus_0.03": out["runs"]["D1"]["acc"] >= M - 0.03,
                       "D2_ge_M_minus_0.03": out["runs"]["D2"]["acc"] >= M - 0.03,
                       "D3_seed_gap_gt_0.05": abs(out["runs"]["D3"]["acc"] - out["l12_peft_acc"]) > 0.05}
    (ROOT / "research" / "results" / "block_l13_peft_diagnostic.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
