"""research/guard/weights.py: the release only ships the files that were scored."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "guard"))
import weights  # noqa: E402


def test_verify_accepts_matching_files_and_rejects_the_rest(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    sums = tmp_path / "sums"
    lines = []
    for name, body in (("model.onnx", b"weights"), ("tokenizer.json", b"{}"), ("guard_version.txt", b"v\n")):
        (folder / name).write_bytes(body)
        lines.append(f"{hashlib.sha256(body).hexdigest()}  {name}")
    sums.write_text("\n".join(lines) + "\n")
    assert weights.verify(folder, sums) == []
    (folder / "model.onnx").write_bytes(b"other weights")
    (folder / "tokenizer.json").unlink()
    assert weights.verify(folder, sums) == ["model.onnx differs from the version that was scored", "tokenizer.json is missing"]


def test_committed_checksums_list_the_three_files():
    names = [line.split()[1] for line in weights.CHECKSUMS.read_text().splitlines()]
    assert sorted(names) == sorted(weights.FILES)
