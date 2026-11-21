"""Build the SYNTHETIC SAM + finance datasets (research/data/synth_{sam,fin}_v1/).

All rows are synthetic: facts come from research/synth/facts.py, labels from its explicit rules,
text from a non-evaluated model (research/synth/render.py). See research/PLAN.md block L.

Splits (per domain), split by rule family rather than at random:
  train, guard, dev      : families in the train set (phase A rules); disjoint facts
  test_heldout           : families that never appear in train/guard/dev (a new kind of fraud, a new kind
                           of review case, a new kind of legitimate request)
  stream                 : positions 0..A-1 are phase A (like train), the rest are phase B, where the
                           drift knob is on (new fraud pattern / changed SAM policy)

  python research/synth/build.py facts                 # sizes only, no model calls
  python research/synth/build.py render [--limit N]    # render (resumable; cached)
  python research/synth/build.py write                 # needs a complete render; writes files + manifest
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT))
from slmesh.learn.guard import NearDup  # noqa: E402
from synth import facts as F  # noqa: E402
from synth import render as R  # noqa: E402

SEED = 20261120
SIZES = {"train": 250, "guard": 140, "dev": 60, "test_heldout": 100, "stream_A": 50, "stream_B": 100}
OUT = ROOT / "research" / "data"
import os  # noqa: E402
CACHE = Path(os.environ.get("SYNTH_CACHE", Path.home() / "slmesh-work" / "render_cache.jsonl"))  # outside iCloud Documents, which evicts files
DOMAINS = {"sam": "synth_sam_v1", "fin": "synth_fin_v1"}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _fact_key(it: F.Item) -> str:
    return _sha(json.dumps([it.domain, it.facts], sort_keys=True))[:16]


def make_items(domain: str) -> list[dict]:
    """Return rows (without text) for every split of one domain, facts disjoint across splits."""
    held = F.heldout(domain)
    fams = F.families(domain)
    train_fams = [(f, w) for f, w in fams if f not in held]
    test_fams = [(f, w) for f, w in fams if f in held]
    seen: set[str] = set()
    rows: list[dict] = []

    def draw(split: str, n: int, pool, phase: str, seed: int, drift_share: float = 0.0):
        rng = random.Random(seed)
        got, guard_ = 0, 0
        while got < n:
            guard_ += 1
            if guard_ > n * 200:
                raise RuntimeError(f"cannot fill {domain}/{split}")
            if drift_share and rng.random() < drift_share:
                it = F.build_drift_item(domain, phase, rng)
            else:
                fam = rng.choices([f for f, _ in pool], [w for _, w in pool])[0]
                it = F.build_item(domain, fam, phase, rng)
            if it is None:
                continue
            k = _fact_key(it)
            if k in seen:
                continue
            seen.add(k)
            rows.append({"id": f"{domain}-{split}-{got:04d}", "domain": domain, "split": split, "phase": phase,
                         "item": it})
            got += 1

    draw("train", SIZES["train"], train_fams, "A", SEED + 1)
    draw("guard", SIZES["guard"], train_fams, "A", SEED + 2)
    draw("dev", SIZES["dev"], train_fams, "A", SEED + 3)
    draw("test_heldout", SIZES["test_heldout"], test_fams, "A", SEED + 4)
    draw("stream_A", SIZES["stream_A"], train_fams, "A", SEED + 5)
    draw("stream_B", SIZES["stream_B"], fams, "B", SEED + 6, drift_share=0.4)
    return rows


def all_rows() -> list[dict]:
    return [r for d in DOMAINS for r in make_items(d)]


def report_facts(rows: list[dict]) -> None:
    for d in DOMAINS:
        print(f"== {d}")
        by = collections.defaultdict(collections.Counter)
        for r in rows:
            if r["domain"] == d:
                by[r["split"]][r["item"].label] += 1
        for sp, c in by.items():
            print(f"  {sp:13s} n={sum(c.values()):4d}  " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
        amb = sum(r["item"].ambiguous for r in rows if r["domain"] == d)
        n = sum(1 for r in rows if r["domain"] == d)
        print(f"  ambiguous (missing-information) items: {amb}/{n} = {amb / n:.1%}")
        fam = collections.Counter((r["split"], r["item"].family) for r in rows if r["domain"] == d)
        tr = {f for (s, f) in fam if s in ("train", "guard", "dev")}
        te = {f for (s, f) in fam if s == "test_heldout"}
        print(f"  train families {len(tr)}; held-out families {sorted(te)}; overlap {sorted(tr & te)}")


def render_rows(rows: list[dict], limit: int | None, workers: int) -> dict[str, dict]:
    order = sorted(rows, key=lambda r: _sha(r["id"]))  # shuffled but stable, so a partial run is a fair sample
    if limit:
        order = order[:limit]
    jobs = [(r["id"], r["item"], int(_sha(r["id"])[:8], 16)) for r in order]
    rr = R.Renderer(CACHE, workers=workers)
    out = {}
    for i in range(0, len(jobs), 100):
        for res in rr.render(jobs[i:i + 100]):
            out[res["id"]] = res
        ok = sum(v["text"] is not None for v in out.values())
        print(f"done {len(out)}/{len(jobs)}  rendered ok {ok}", flush=True)
    return out


def write(rows: list[dict], rendered: dict[str, dict]) -> None:
    drops = collections.Counter()
    final: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        res = rendered.get(r["id"])
        if res is None or res["text"] is None:
            drops[("render_failed", r["domain"], r["split"])] += 1
            continue
        it = r["item"]
        final[r["domain"]].append({
            "id": r["id"], "text": res["text"], "label": it.label, "domain": r["domain"], "split": r["split"],
            "phase": r["phase"], "family": it.family, "rule": it.rule, "ambiguous": it.ambiguous,
            "attempts": res["attempts"], "distractors": it.distractors, "facts": it.facts,
        })
    manifest = {
        "synthetic": True, "seed": SEED, "sizes": SIZES, "labels": [F.ALLOW, F.DENY, F.REVIEW],
        "generator_sha": {p: _sha((HERE / p).read_text())[:16] for p in ("facts.py", "render.py", "build.py")},
        "renderer": {"model": R.MODEL, "digest": R.model_digest(), "prompt_template_sha": R.prompt_template_sha(),
                     "temperature": R.TEMPERATURE, "max_tries": R.MAX_TRIES},
        "domains": {},
    }
    for d, name in DOMAINS.items():
        rows_d = final[d]
        by_split = collections.defaultdict(list)
        for x in rows_d:
            by_split[x["split"]].append(x)
        # near-duplicate removal against guard and held-out test (training must not see them), and within train
        blocked = NearDup([x["text"] for s in ("guard", "test_heldout") for x in by_split[s]])
        kept = []
        for x in by_split["train"] + by_split["dev"]:
            if blocked(x["text"]):
                drops[("near_dup_of_guard_or_test", d, x["split"])] += 1
            else:
                kept.append(x)
        for x in by_split["stream_A"]:
            kept.append(x)
        by_split["train"] = [x for x in kept if x["split"] == "train"]
        by_split["dev"] = [x for x in kept if x["split"] == "dev"]
        by_split["stream_A"] = [x for x in kept if x["split"] == "stream_A"]
        outdir = OUT / name
        outdir.mkdir(parents=True, exist_ok=True)
        files = {}
        stream = [dict(x, pos=i) for i, x in enumerate(by_split["stream_A"] + by_split["stream_B"])]
        for sp, data in (("train", by_split["train"]), ("guard", by_split["guard"]), ("dev", by_split["dev"]),
                         ("test_heldout", by_split["test_heldout"]), ("stream", stream)):
            p = outdir / f"{sp}.jsonl"
            body = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data)
            p.write_text(body)
            files[sp] = {"path": str(p.relative_to(ROOT)), "n": len(data), "sha256": _sha(body),
                         "labels": dict(collections.Counter(x["label"] for x in data))}
        manifest["domains"][d] = files
    manifest["drops"] = {"|".join(k): v for k, v in sorted(drops.items())}
    (OUT / "synth_v1_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["facts", "render", "write"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    rows = all_rows()
    if a.stage == "facts":
        report_facts(rows)
        return
    rendered = render_rows(rows, a.limit, a.workers)
    if a.stage == "write":
        if len(rendered) < len(rows):
            sys.exit("render incomplete")
        write(rows, rendered)


if __name__ == "__main__":
    main()
