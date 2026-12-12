cd ~/slmesh-work/main-copy/research/quant
P=~/slmesh-work/venv-peft/bin/python; Q=~/slmesh-work/quant; export HF_HUB_OFFLINE=1
( while true; do sleep 20; b=$(pmset -g batt | grep -o '[0-9]*%' | head -1 | tr -d %); \
  if pmset -g batt | grep -q discharging && [ "$b" -le 6 ]; then echo "BATTERY ${b}%: stopping, rerun to resume"; pkill -f compare.py; exit; fi; done ) &
guard=$!
for bits in 4 8; do
  $P compare.py run $Q/cisco-${bits}bit cisco-${bits}bit --n 800 || exit 1
  $P compare.py run $Q/cisco-${bits}bit cisco-${bits}bit-b --n 1200 --items security_p31b || exit 1
done
echo "== first 800"; $P compare.py report cisco-4bit cisco-8bit
echo "== newer set, 1200"; $P compare.py report cisco-4bit-b cisco-8bit-b; kill $guard
