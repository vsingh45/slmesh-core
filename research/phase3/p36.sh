#!/bin/bash
# P3-6: a clean Linux container, the documented steps (docs/auto.md: pip install -e ".[train]"), then `slmesh auto` on each template.
# The model servers of the strong nodes run on the host (Ollama; llama-server on :8081), a documented step. The user's inputs are the mesh
# folder, its examples.jsonl and, for security, definitions.json and shortlist.txt. Run on the Mac with OrbStack/Docker.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$HOME/slmesh-work/phase3/run/p36
rm -rf "$OUT" && mkdir -p "$OUT/repo" "$OUT/user"
git -C "$ROOT" archive HEAD | tar -x -C "$OUT/repo"
PYTHONPATH="$ROOT/research/phase3:$ROOT" "$HOME/slmesh-work/venv-peft/bin/python" - "$OUT/user" <<'PY'
import sys
from pathlib import Path
import common as C
for d in C.DOMAINS:
    folder = Path(sys.argv[1]) / d
    C.prepare(d, folder)
    (folder / "data" / "cheap.json").unlink()  # the user has no trained model
PY
docker run --rm --network host -v "$OUT/repo:/repo" -v "$OUT/user:/user" python:3.11-slim bash -c '
  start=$(date +%s)
  cp -r /repo /tmp/slmesh && cd /tmp/slmesh && pip install -q -e ".[train]" || { echo "INSTALL FAILED"; exit 1; }
  echo "install seconds: $(( $(date +%s) - start ))"
  for d in finance security sam; do
    t=$(date +%s)
    slmesh auto /user/$d/mesh.yaml --data /user/$d/data/examples.jsonl --no-serve; rc=$?
    echo "RESULT $d exit=$rc seconds=$(( $(date +%s) - t ))"
  done
' 2>&1 | tee "$OUT/log.txt"
