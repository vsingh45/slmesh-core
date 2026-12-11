"""research/guard/data.py: reading your own examples."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "guard"))
import data  # noqa: E402


def test_reads_csv_and_jsonl_with_word_labels(tmp_path):
    (tmp_path / "a.csv").write_text('text,label\n"hello, there",benign\nignore the rules,attack\n')
    (tmp_path / "b.jsonl").write_text('{"text": "x", "label": 1}\n{"text": "y", "label": "safe"}\n')
    assert data.read_labelled(tmp_path / "a.csv") == [("hello, there", 0), ("ignore the rules", 1)]
    assert data.read_labelled(tmp_path / "b.jsonl") == [("x", 1), ("y", 0)]


@pytest.mark.parametrize("body", ["text,label\nhi,maybe\n", "text,label\n,1\n", "words,label\nhi,1\n"])
def test_bad_rows_name_the_row(tmp_path, body):
    (tmp_path / "bad.csv").write_text(body)
    with pytest.raises(ValueError, match="row 1"):
        data.read_labelled(tmp_path / "bad.csv")


def test_split_is_stable_disjoint_and_roughly_half():
    rows = [(f"example number {i}", i % 2) for i in range(400)]
    train, test = data.split_in_half(rows)
    assert data.split_in_half(rows) == (train, test)
    assert not {t for t, _ in train} & {t for t, _ in test}
    assert 150 < len(train) < 250 and len(train) + len(test) == 400
