"""Which test items have a close copy in the training data? Run after evaluate.py: it re-scores both models without them.

    python research/guard/overlap.py

`similarity_to` is also used by adapt.py to find near copies (cosine of char 4-5-gram TF-IDF, texts cut to 2,000 characters).
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import data
from sklearn.feature_extraction.text import TfidfVectorizer

NEAR_COPY = 0.7


def similarity_to(reference: list[str], texts: list[str], chunk: int = 1000) -> np.ndarray:
    """For each of `texts`, its highest similarity to any text in `reference`."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=1, sublinear_tf=True)
    X = vec.fit_transform([t[:2000] for t in reference])
    best = [np.asarray((vec.transform([t[:2000] for t in texts[i:i + chunk]]) @ X.T).max(axis=1).todense()).ravel()
            for i in range(0, len(texts), chunk)]
    return np.concatenate(best) if best else np.zeros(0)


def main() -> None:
    train = [t for t, _ in data.training_rows()]
    tests = data.test_sets()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), min_df=1, sublinear_tf=True)
    X = vec.fit_transform([t[:2000] for t in train])
    errors = json.load(open(data.DATA / "errors-deberta-2-all-tests.json"))
    wrong = {(e["set"], e["text"]) for e in errors}
    old_errors = {(e["set"], e["text"]) for e in json.load(open(data.DATA / "errors-deberta-1-all-tests.json"))}
    for name, rows in tests.items():
        Y = vec.transform([t[:2000] for t, _ in rows])
        best = np.asarray((Y @ X.T).max(axis=1).todense()).ravel()
        for cut in (0.9, 0.7):
            dup = best >= cut
            print(f"{name[:40]:40} similarity>={cut}: {dup.sum()}/{len(rows)} test items have a close copy in training")
        for label, kind in ((1, "attacks caught"), (0, "false alarms")):
            idx = [i for i, (t, y) in enumerate(rows) if y == label and best[i] < 0.7]
            if not idx:
                continue
            for who, errs in (("old", old_errors), ("new", wrong)):
                n = sum(((name, rows[i][0]) not in errs) if label else ((name, rows[i][0]) in errs) for i in idx)
                print(f"      without them, {who} model: {kind} {n}/{len(idx)} ({n/len(idx):.1%})")


if __name__ == "__main__":
    main()
