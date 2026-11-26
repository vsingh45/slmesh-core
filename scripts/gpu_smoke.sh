#!/usr/bin/env bash
# One-shot smoke test of the Agent Lightning / verl step on a rented Linux box with an NVIDIA GPU of architecture 8.0 or newer (A100, L40S, RTX 3090/4090, H100).
# NOT RUN YET. Written from Agent Lightning's scripts/setup_verl.sh and docs (2026-11-26). Expect to fix something; read the log, do not paper over it.
# Usage:  bash gpu_smoke.sh <path-to-kit-folder-with-run/-and-slmesh/>      Cost control: this script ends by printing "DONE - DESTROY THE INSTANCE".
set -euxo pipefail
KIT="$(cd "${1:?path to the kit folder}" && pwd)"
LOG="$KIT/gpu_smoke.log"; exec > >(tee -a "$LOG") 2>&1
nvidia-smi; python3 --version; df -h . | tail -1
nvidia-smi --query-gpu=compute_cap --format=csv,noheader     # must be 8.0 or higher
command -v uv >/dev/null || pip install -q uv
cd "$KIT"
[ -d agent-lightning ] || git clone --depth 1 https://github.com/microsoft/agent-lightning.git
cd agent-lightning
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .          # agentlightning from the cloned source
CUDA_VARIANT=$(nvidia-smi | grep -o 'CUDA Version: [0-9]*' | awk '{print ($3>=13)?"cu130":"cu129"}')
bash scripts/setup_verl.sh 0.8.0 "$CUDA_VARIANT" .venv        # builds flash-attn from source: 10 to 30 minutes of billed time
source .venv/bin/activate
python -c "import verl, vllm, torch, agentlightning as a; print('VERSIONS', verl.__version__, vllm.__version__, torch.__version__, a.__version__, torch.cuda.is_available())"
cd "$KIT/run"
export PYTHONPATH="$KIT:${PYTHONPATH:-}"
bash run_local.sh trainer.total_training_steps=3 || echo "TRAINING EXIT CODE $?"
echo "---- rewards the server saw ----"; grep -c reward agl-server.log || true
cd "$KIT"; python -m pip install -q "slmesh @ file://$KIT" 2>/dev/null || true
echo "DONE - DESTROY THE INSTANCE"
