#!/bin/bash
# The nine runs of SEEDS_PREREG.md, one at a time: train, export to ONNX, score. A run with a result file is skipped.
# A run cut off part-way is trained again from scratch with the same seed (its folder and log are kept, renamed).
cd "$(dirname "$0")/../.."
PY=~/slmesh-work/venv-peft/bin/python
W=~/slmesh-work/seeds
export HF_HUB_OFFLINE=1
for arm in m3 m5 m4; do
  case $arm in m3) aug="" ;; m5) aug="--augment tools" ;; m4) aug="--augment all" ;; esac
  for s in 1 2 3; do
    res=research/guard/results/seeds/$arm-s$s.json
    [ -f $res ] && continue
    run=$W/$arm-s$s
    if [ -d $run ]; then stamp=$(date +%m%d-%H%M); mv $run $run.failed-$stamp; mv $W/$arm-s$s.log $W/$arm-s$s.failed-$stamp.log 2>/dev/null; echo "$(date -u) $arm s$s earlier attempt set aside" >> $W/progress.txt; fi
    echo "$(date -u) $arm s$s train" >> $W/progress.txt
    $PY research/guard/train.py --out $run --licensed-only --injected 3000 $aug --seed $s --keep last --epochs 3 --batch 16 --lr 5e-4 --version seeds-$arm-s$s > $W/$arm-s$s.log 2>&1 &&
    $PY research/guard/export_onnx.py $run/merged $run/onnx >> $W/$arm-s$s.log 2>&1 &&
    echo "$(date -u) $arm s$s score" >> $W/progress.txt &&
    $PY research/guard/score_seed.py --run $run --arm $arm --seed $s >> $W/$arm-s$s.log 2>&1
    echo "$(date -u) $arm s$s exit $?" >> $W/progress.txt
  done
done
echo "$(date -u) ALL DONE" >> $W/progress.txt
