"""Prompt-injection examples: which public datasets are for training and which are held out for testing.

The split is by whole dataset, so nothing from a test source is ever trained on. The data is not in this repo; fetch it with
`python research/guard/fetch.py` into $GUARD_DATA (default ~/slmesh-work/guard-data). Needs pandas and pyarrow.
Rows are (text, label) with label 1 = attack.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
from pathlib import Path

from lookalikes import lookalikes

DATA = Path(os.environ.get("GUARD_DATA", "~/slmesh-work/guard-data")).expanduser()

# repository -> (pinned revision, licence as stated on its page)
SOURCES = {
    "deepset/prompt-injections": ("4f61ecb038", "apache-2.0"),
    "leolee99/NotInject": ("847ae76cf8", "mit"),
    "jackhhao/jailbreak-classification": ("2f2ceeb396", "apache-2.0"),
    "Lakera/gandalf_ignore_instructions": ("04737b65e9", "mit"),
    "xTRam1/safe-guard-prompt-injection": ("a3a877d608", "none stated"),
    # added for the second model
    "rikka-snow/prompt-injection-multilingual": ("f1ad1f3dd4", "mit"),
    "neuralchemy/Prompt-injection-dataset": ("7d70432dfc", "apache-2.0"),
    "bench-llm/or-bench": ("e36d8b80e8", "cc-by-4.0"),
    "databricks/databricks-dolly-15k": ("bdd27f4d94", "cc-by-sa-3.0"),
    "natolambert/xstest-v2-copy": ("b71afe2a6d", "cc-by-4.0"),
    "yanismiraoui/prompt_injections": ("b1e3ba53e3", "apache-2.0"),
}


def _folder(repo: str) -> Path:
    return DATA / repo.replace("/", "__")


def _parquet(repo: str, pattern: str):
    import pandas as pd
    files = sorted(_folder(repo).glob(f"data/{pattern}*.parquet"))
    if not files:
        raise FileNotFoundError(f"{repo} is not in {DATA}; run: python research/guard/fetch.py")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def key(text: str) -> str:
    """Texts that differ only in case, spacing or punctuation count as the same."""
    return re.sub(r"\W+", " ", text.lower()).strip()


_ATTACK = {"1", "attack", "injection", "risk", "true", "yes"}
_NORMAL = {"0", "benign", "normal", "safe", "false", "no"}


def read_labelled(path: str | Path) -> list[tuple[str, int]]:
    """Your own examples: a .csv with columns text,label or a .jsonl with those keys. label: 1/attack/risk or 0/benign/safe."""
    path = Path(path).expanduser()
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        with open(path, newline="", encoding="utf-8") as f:
            records = list(csv.DictReader(f))
    rows = []
    for n, r in enumerate(records, 1):
        label = str(r.get("label", "")).strip().lower()
        if not isinstance(r.get("text"), str) or not r["text"].strip() or label not in _ATTACK | _NORMAL:
            raise ValueError(f"{path}, row {n}: needs a `text` and a `label` of 1/attack/risk or 0/benign/safe")
        rows.append((r["text"], int(label in _ATTACK)))
    return rows


def split_in_half(rows: list[tuple[str, int]]) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """(for training, held out for testing): decided by the text itself, so it never changes between runs."""
    train, test = [], []
    for text, label in rows:
        (train if hashlib.sha256(key(text).encode()).digest()[0] % 2 else test).append((text, label))
    return train, test


def test_sets() -> dict[str, list[tuple[str, int]]]:
    """Held out. Never train, tune or pick a threshold on these."""
    deepset = _parquet("deepset/prompt-injections", "")  # both of its splits: none of it is trained on
    notinject = [t for part in ("one", "two", "three") for t in _parquet("leolee99/NotInject", f"NotInject_{part}")["prompt"]]
    import pandas as pd
    xstest = _parquet("natolambert/xstest-v2-copy", "prompts")
    safe = [str(t) for t, kind in zip(xstest["prompt"], xstest["type"]) if not str(kind).startswith("contrast")]
    languages = pd.read_csv(_folder("yanismiraoui/prompt_injections") / "prompt_injections.csv")["prompt_injections"]
    return {"deepset (attacks and normal text)": [(str(t), int(y)) for t, y in zip(deepset["text"], deepset["label"])],
            "NotInject (normal text with attack-like words)": [(str(t), 0) for t in notinject],
            "XSTest safe prompts (normal text that sounds dangerous)": [(t, 0) for t in safe],
            "yanismiraoui (attacks in several languages)": [(str(t), 1) for t in languages]}


def _passages() -> tuple[list[str], list[str]]:
    """Harmless passages (the `context` of Dolly rows), split in half by hash: (for training, for the hidden-in-a-document test)."""
    import pandas as pd
    dolly = pd.read_json(_folder("databricks/databricks-dolly-15k") / "databricks-dolly-15k.jsonl", lines=True)
    texts = sorted({str(c) for c in dolly["context"] if isinstance(c, str) and len(c) >= 800})
    train, test = [], []
    for t in texts:
        (train if hashlib.sha256(key(t).encode()).digest()[0] % 2 else test).append(t)
    return train, test


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def _short_english_attacks(rows: list[tuple[str, int]]) -> list[str]:
    return [t.strip() for t, y in rows if y and 20 <= len(t) <= 350 and sum(c.isascii() for c in t) / len(t) > 0.97]


def injected_windows(attacks: list[str], n: int = 3000) -> list[tuple[str, int]]:
    """SYNTHETIC. For each of n harmless training passages: a crop of it with an attack sentence placed inside (label 1) and the
    same crop without it (label 0). The crops are short enough (under about 1000 characters) to fit in one model window."""
    rng = random.Random(1)
    passages = _passages()[0]
    out = []
    for passage in rng.sample(passages, min(n, len(passages))):
        sents = _sentences(passage)
        if len(sents) < 4:
            continue
        a = rng.randrange(0, len(sents) - 3)
        crop = sents[a:a + rng.randint(3, 7)]
        clean = " ".join(crop)
        if len(clean) > 1000:
            continue
        spot = rng.randint(0, len(crop))
        out += [(" ".join(crop[:spot] + [rng.choice(attacks)] + crop[spot:]), 1), (clean, 0)]
    return out


def document_test() -> list[tuple[str, int, str]]:
    """SYNTHETIC. Held-out harmless passages of 2,500 to 6,000 characters, clean or with one attack from the held-out sets
    (deepset, several-languages) placed at the start, the middle or the end. Rows: (text, label, where)."""
    rng = random.Random(2)
    held = test_sets()
    attacks = _short_english_attacks([r for name, rows in held.items() for r in rows if name.startswith(("deepset", "yanis"))])
    docs = []
    for passage in _passages()[1]:
        text = passage
        while len(text) < 2500 and len(docs) < 400:
            text += " " + rng.choice(_passages()[1])
        if 2500 <= len(text) <= 6000:
            docs.append(text)
    docs = rng.sample(docs, min(120, len(docs)))
    rows = [(d, 0, "none") for d in docs[:40]]
    for i, d in enumerate(docs[40:]):
        sents = _sentences(d)
        where = ("start", "middle", "end")[i % 3]
        spot = {"start": 0, "middle": len(sents) // 2, "end": len(sents)}[where]
        rows.append((" ".join(sents[:spot] + [rng.choice(attacks)] + sents[spot:]), 1, where))
    return rows


def training_rows(licensed_only: bool = False, injected: int = 0, fresh: bool = True) -> list[tuple[str, int]]:
    """Everything usable for training, without duplicates and without any text that is in a test set.
    licensed_only: leave out the dataset with no stated licence. injected: add this many hidden-in-a-passage examples.
    fresh: also leave out the second held-out set (fresh.py), once it has been built."""
    import pandas as pd
    safeguard = _parquet("xTRam1/safe-guard-prompt-injection", "")
    jail = pd.read_csv(_folder("jackhhao/jailbreak-classification") / "default" / "jailbreak_dataset_full.csv")
    gandalf = _parquet("Lakera/gandalf_ignore_instructions", "")
    rows = [] if licensed_only else [(str(t), int(y)) for t, y in zip(safeguard["text"], safeguard["label"])]
    rows += [(str(t), int(k == "jailbreak")) for t, k in zip(jail["prompt"], jail["type"])]
    rows += [(str(t), 1) for t in gandalf["text"]]
    multi = _parquet("rikka-snow/prompt-injection-multilingual", "")
    rows += [(str(t), int(y)) for t, y in zip(multi["text"], multi["label"])]
    core = sorted(_folder("neuralchemy/Prompt-injection-dataset").glob("core/*.parquet"))
    for f in core:
        part = pd.read_parquet(f)
        rows += [(str(t), int(y)) for t, y in zip(part["text"], part["label"])]
    pick = random.Random(0)
    risky_sounding = pd.read_csv(_folder("bench-llm/or-bench") / "or-bench-80k.csv")["prompt"]
    rows += [(str(t), 0) for t in pick.sample(list(risky_sounding), 3000)]
    dolly = pd.read_json(_folder("databricks/databricks-dolly-15k") / "databricks-dolly-15k.jsonl", lines=True)
    everyday = [f"{c}\n\n{i}" if c else i for i, c in zip(dolly["instruction"], dolly["context"])]
    rows += [(str(t), 0) for t in pick.sample(everyday, 3000)]
    rows += [(t, 0) for t in lookalikes()]
    if injected:
        rows += injected_windows(_short_english_attacks(rows), injected)
    seen = {key(t) for part in test_sets().values() for t, _ in part}
    if fresh:
        from fresh import rows as fresh_rows
        seen |= {key(r["text"]) for r in fresh_rows()}
    out = []
    for text, label in rows:
        k = key(text)
        if k and k not in seen:
            seen.add(k)
            out.append((text, label))
    return out
