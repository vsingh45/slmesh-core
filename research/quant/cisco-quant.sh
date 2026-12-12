cd ~/slmesh-work/main-copy/research/quant
P=~/slmesh-work/venv-peft/bin/python
S=$(ls -d ~/.cache/huggingface/hub/models--fdtn-ai--Foundation-Sec-1.1-8B-Instruct/snapshots/*)
Q=~/slmesh-work/quant
export HF_HUB_OFFLINE=1
( while true; do sleep 20; b=$(pmset -g batt | grep -o '[0-9]*%' | head -1 | tr -d %); \
  if pmset -g batt | grep -q discharging && [ "$b" -le 6 ]; then echo "BATTERY ${b}%: stopping, rerun to resume"; pkill -f compare.py; pkill -f mlx_lm; exit; fi; done ) &
guard=$!
for bits in 4 8; do
  [ -f $Q/cisco-${bits}bit/model.safetensors.index.json ] || [ -f $Q/cisco-${bits}bit/model.safetensors ] || { rm -rf $Q/cisco-${bits}bit; $P compare.py convert $S $bits $Q/cisco-${bits}bit || exit 1; }
  $P compare.py run $Q/cisco-${bits}bit cisco-${bits}bit --n 400 || exit 1
done
$P compare.py report cisco-4bit cisco-8bit; kill $guard
