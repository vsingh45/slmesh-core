"""Move the detector's weights between your disk and a private Hugging Face repo, and check they are the ones we evaluated.

    python research/guard/weights.py upload <folder> <owner/name>     # once; needs `hf auth login` or HF_TOKEN
    python research/guard/weights.py download <owner/name> <folder> [--revision SHA]   # CI does this; needs HF_TOKEN
    python research/guard/weights.py verify <folder>                  # compares with model-files.sha256

The weights are never committed. model-files.sha256 is committed, so a release cannot ship files other than those that were
scored (research/guard/results). Needs huggingface_hub for upload and download.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

CHECKSUMS = Path(__file__).with_name("model-files.sha256")
MODEL_FILES = ("model.onnx", "tokenizer.json", "guard_version.txt")
FILES = MODEL_FILES + tuple(f"tools/{name}" for name in MODEL_FILES)  # tools/: the second model, for tool calls


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(folder: Path, checksums: Path = CHECKSUMS) -> list[str]:
    """Problems found (empty: the folder holds exactly the files that were scored)."""
    expected = dict(line.split()[::-1] for line in checksums.read_text().splitlines() if line.strip())
    problems = []
    for name, want in expected.items():
        path = folder / name
        if not path.is_file():
            problems.append(f"{name} is missing")
        elif sha256(path) != want:
            problems.append(f"{name} differs from the version that was scored")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload")
    up.add_argument("folder")
    up.add_argument("repo")
    down = sub.add_parser("download")
    down.add_argument("repo")
    down.add_argument("folder")
    down.add_argument("--revision")
    ver = sub.add_parser("verify")
    ver.add_argument("folder")
    a = ap.parse_args()
    folder = Path(a.folder).expanduser()
    if a.cmd == "upload":
        problems = verify(folder)
        if problems:
            print("not uploading:", "; ".join(problems))
            return 1
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.repo, repo_type="model", private=True, exist_ok=True)
        info = api.upload_folder(folder_path=str(folder), repo_id=a.repo, repo_type="model", allow_patterns=list(FILES))
        print(f"uploaded to {a.repo}; revision {info.oid}")
        return 0
    if a.cmd == "download":
        from huggingface_hub import snapshot_download
        snapshot_download(a.repo, repo_type="model", revision=a.revision, local_dir=folder, allow_patterns=list(FILES))
    problems = verify(folder)
    print("; ".join(problems) if problems else f"{folder}: all files match model-files.sha256")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
