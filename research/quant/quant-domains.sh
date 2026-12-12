cd ~/slmesh-work/main-copy/research/quant
P=~/slmesh-work/venv-peft/bin/python; Q=~/slmesh-work/quant; export HF_HUB_OFFLINE=1
( while true; do sleep 20; b=$(pmset -g batt | grep -o '[0-9]*%' | head -1 | tr -d %); \
  if pmset -g batt | grep -q discharging && [ "$b" -le 6 ]; then echo "BATTERY ${b}%: stopping, rerun to resume"; pkill -f compare.py; exit; fi; done ) &
guard=$!
for m in cisco qwen; do for d in finance sam; do for bits in 4 8; do
  $P compare.py run $Q/$m-${bits}bit $m-${bits}bit-$d --n 300 --items ${d}_p31 || exit 1
done; echo "== $m $d"; $P compare.py report $m-4bit-$d $m-8bit-$d; done; done
kill $guard
