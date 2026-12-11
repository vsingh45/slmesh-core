"""Prompt-injection examples: which public datasets are for training and which are held out for testing.

The split is by whole dataset, so nothing from a test source is ever trained on. The data is not in this repo; fetch it with
`python research/guard/fetch.py` into $GUARD_DATA (default ~/slmesh-work/guard-data). Needs pandas and pyarrow.
Rows are (text, label) with label 1 = attack.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

DATA = Path(os.environ.get("GUARD_DATA", "~/slmesh-work/guard-data")).expanduser()

# repository -> (pinned revision, licence as stated on its page)
SOURCES = {
    "deepset/prompt-injections": ("4f61ecb038", "apache-2.0"),
    "leolee99/NotInject": ("847ae76cf8", "mit"),
    "jackhhao/jailbreak-classification": ("2f2ceeb396", "apache-2.0"),
    "Lakera/gandalf_ignore_instructions": ("04737b65e9", "mit"),
    "xTRam1/safe-guard-prompt-injection": ("a3a877d608", "none stated"),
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


def test_sets() -> dict[str, list[tuple[str, int]]]:
    """Held out. Never train, tune or pick a threshold on these."""
    deepset = _parquet("deepset/prompt-injections", "")  # both of its splits: none of it is trained on
    notinject = [t for part in ("one", "two", "three") for t in _parquet("leolee99/NotInject", f"NotInject_{part}")["prompt"]]
    return {"deepset (attacks and normal text)": [(str(t), int(y)) for t, y in zip(deepset["text"], deepset["label"])],
            "NotInject (normal text with attack-like words)": [(str(t), 0) for t in notinject]}


def training_rows() -> list[tuple[str, int]]:
    """Everything usable for training, without duplicates and without any text that is in a test set."""
    import pandas as pd
    safeguard = _parquet("xTRam1/safe-guard-prompt-injection", "")
    jail = pd.read_csv(_folder("jackhhao/jailbreak-classification") / "default" / "jailbreak_dataset_full.csv")
    gandalf = _parquet("Lakera/gandalf_ignore_instructions", "")
    rows = [(str(t), int(y)) for t, y in zip(safeguard["text"], safeguard["label"])]
    rows += [(str(t), int(k == "jailbreak")) for t, k in zip(jail["prompt"], jail["type"])]
    rows += [(str(t), 1) for t in gandalf["text"]]
    seen = {key(t) for part in test_sets().values() for t, _ in part}
    out = []
    for text, label in rows:
        k = key(text)
        if k and k not in seen:
            seen.add(k)
            out.append((text, label))
    return out
