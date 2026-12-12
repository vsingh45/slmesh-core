set -e
cd ~/slmesh-work/main-copy
PY=~/slmesh-work/venv-peft/bin/python
export SLMESH_SERVICE_TOKEN=T HF_HUB_OFFLINE=1
run() {  # folder port name flags
  $PY -c "import sys; from slmesh.cli import main; sys.exit(main())" guard --model "$1" --port "$2" > ~/slmesh-work/guard-serve-$3.log 2>&1 &
  pid=$!
  for i in $(seq 60); do curl -s localhost:$2/v1/health >/dev/null && break; sleep 2; done
  $PY research/guard/evaluate.py --url http://localhost:$2 --token T --name $3 $4
  kill $pid; wait $pid 2>/dev/null || true
}
run ~/slmesh-work/guard-model-2/onnx 8002 deberta-2-documents "--only-documents"
run ~/slmesh-work/guard-model-3/onnx 8003 deberta-3 "--documents"
echo SCORED
