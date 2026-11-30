#!/bin/bash
# Full confirmatory matrix: 11 arms x seeds 0,13,29, 100 epochs, RTX 3090.
# Protocol: docs/REVISION_PROTOCOL_V1.md gate E (after gate D amendment 2026-11-28).
set -u
cd /root/bsfmix
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
PY=~/venv-rev/bin/python
BUDGET=experiments/revision_v1c_rms_t8.json
SHIFTS=clean,brightness,gamma,contrast,lowfreq_warp,blur,noise,jpeg,defocus

run_one() {
  arm=$1; seed=$2; epochs=$3
  case $arm in
    none)          flags="--mode none";;
    soft-visible)  flags="--mode soft-visible --aug-prob 0.5";;
    soft-matched)  flags="--mode soft-matched --aug-prob 0.5 --rms-budget $BUDGET";;
    soft-free)     flags="--mode soft-free --aug-prob 0.5";;
    both)          flags="--fmix 0.5 --band both";;
    low)           flags="--fmix 0.5 --band low";;
    high)          flags="--fmix 0.5 --band high";;
    fact-as-partial) flags="--mode fact-as-partial --aug-prob 0.5";;
    found-pfa)     flags="--mode found-pfa --aug-prob 0.5";;
    apr-p)         flags="--mode apr-p --aug-prob 0.5";;
    pasta)         flags="--mode pasta --aug-prob 0.5";;
    spatial)       flags="--mode spatial --aug-prob 0.5";;
    *) echo "UNKNOWN ARM $arm"; return 1;;
  esac
  name="${arm}-s${seed}"
  if [ -f "runs/revision_v1/${name}/augmentation_summary.json" ]; then
    st=$($PY -c "import json;print(json.load(open('runs/revision_v1/${name}/augmentation_summary.json'))['status'])")
    if [ "$st" = "completed" ]; then echo "train $name already completed, skip"; else echo "train $name prior status=$st, NOT rerunning (keep partial)"; return 0; fi
  else
    $PY -B code/train.py --revision-stage data/neu_revision_v1 \
      --data data/neu_revision_v1/data.rendered.yaml --model yolov8n.pt \
      --out runs/revision_v1 --name "$name" --device 0 \
      --epochs "$epochs" --seed "$seed" --batch 16 --imgsz 640 $flags --no-plots \
      > "runs/matrix_${name}.log" 2>&1
    echo "trained $name exit=$?"
  fi
  for split in val test; do
    tagval=""
    [ "$split" = "test" ] && tagval="-test"
    if [ -f "experiments/revision_v1${tagval}/${name}/complete.json" ]; then
      echo "eval $name $split already complete, skip"; continue
    fi
    w="runs/revision_v1/${name}/weights/best.pt"
    $PY -B code/eval_tta.py --weights "$w" --data-root data/neu_revision_v1 \
      --split "$split" --methods source --device cuda:0 --stream-seed 0 --limit 0 \
      --shifts "$SHIFTS" --severities 2 --out "experiments/revision_v1${tagval}" \
      --run-id "$name" \
      > "runs/matrix_eval_${name}_${split}.log" 2>&1
    echo "eval $name $split exit=$?"
  done
}

for seed in 0 13 29; do
  for arm in none soft-visible soft-matched soft-free both low high fact-as-partial found-pfa apr-p pasta spatial; do
    run_one "$arm" "$seed" 100
  done
done
echo MATRIX_DONE
