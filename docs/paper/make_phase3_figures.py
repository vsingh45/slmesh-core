"""Draw the Phase 3 figures from research/results/phase3. Run from the repository root (needs matplotlib):
python docs/paper/make_phase3_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "research/results/phase3", ROOT / "docs/paper/figures"
load = lambda name: json.loads((DATA / name).read_text())
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#b8b7b2"
DOMAINS = [("finance", "Finance"), ("security", "Security"), ("sam", "SAM (licences)")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})


def save(fig, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def accuracy():
    """P3-1: accuracy of the mesh and of each single node."""
    d = load("p31.json")
    names = {"cheap": "TF-IDF", "tuned": "Tuned 0.6B", "qwen": "Qwen 7B", "strong": "Qwen 7B"}
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0), sharex=True)
    for ax, (key, title) in zip(axes, DOMAINS):
        singles = d[key]["singles"]
        rows = [("Mesh", d[key]["mesh"]["accuracy"])]
        for node, v in singles.items():
            label = "Foundation-sec 8B" if key == "security" and node == "strong" else names[node]
            rows.append((label, v["accuracy"]))
        y = range(len(rows))
        ax.barh(y, [v for _, v in rows], height=0.65, color=[BLUE] + [GREY] * (len(rows) - 1))
        for i, (_, v) in enumerate(rows):
            ax.text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=7)
        ax.set_yticks(list(y), [n for n, _ in rows])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.12)
        ax.set_title(f"{title} (n = {d[key]['items']:,})", fontsize=8)
        ax.set_xlabel("Accuracy")
    save(fig, "fig_p31_accuracy")


def curve():
    """Accuracy of the TF-IDF node against the number of labelled examples."""
    d = load("curve.json")
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for (key, title), colour, marker in zip(DOMAINS, (BLUE, ORANGE, AQUA), "os^"):
        xs = sorted(int(n) for n in d[key])
        ys = [d[key][str(n)]["accuracy"] for n in xs]
        ax.plot(xs, ys, color=colour, marker=marker, markersize=4.5, linewidth=1.5, label=title)
        ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(6, {"finance": 2, "sam": -7}.get(key, -2)), textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 300, 1000], ["50", "100", "300", "1,000"])
    ax.minorticks_off()
    ax.set_xlim(45, 1500)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Labelled training examples")
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_learning_curve")


def replay():
    """P3-3: accuracy per weekly batch. Guarded and frozen gave identical answers."""
    rows = [json.loads(line) for line in (DATA / "p33_batches.jsonl").read_text().splitlines()]
    acc = lambda answers: sum(a["right"] for a in answers) / len(answers)
    xs = [r["batch"] + 1 for r in rows]
    guarded = [acc(r["guarded"]["answers"]) for r in rows]
    unguarded = [acc(r["unguarded"]["answers"]) for r in rows]
    assert guarded == [acc(r["frozen"]) for r in rows]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(xs, guarded, color=BLUE, marker="o", markersize=4.5, linewidth=1.5, label="Guarded (= frozen)")
    ax.plot(xs, unguarded, color=ORANGE, marker="s", markersize=4.5, linewidth=1.5, linestyle="--", label="Unguarded")
    ax.set_xticks(xs)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Weekly batch (from 2026-07-01)")
    ax.set_ylabel("Accuracy")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig_p33_replay")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    accuracy()
    curve()
    replay()
    print("\n".join(sorted(p.name for p in OUT.iterdir())))
