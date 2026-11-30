#!/bin/bash
# Gate E finalization: weight map, val/test summaries for the full matrix.
# Run AFTER run_matrix_e.sh prints MATRIX_DONE.
set -eu
cd /root/bsfmix
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 YOLO_OFFLINE=true YOLO_AUTOINSTALL=false
PY=~/venv-rev/bin/python
$PY - <<'PYEOF'
import json
arms = ["none", "soft-visible", "soft-matched", "soft-free", "both", "low", "high",
        "fact-as-partial", "found-pfa", "apr-p", "pasta", "spatial"]
wm = {}
for arm in arms:
    for seed in (0, 13, 29):
        p = f"runs/revision_v1/{arm}-s{seed}/augmentation_summary.json"
        s = json.load(open(p))
        if s["status"] != "completed":
            raise SystemExit(f"INCOMPLETE: {p}")
        wm[f"{arm}-s{seed}"] = s["completion"]["artifacts"]["best.pt"]["sha256"]
open("experiments/matrix_e_weight_map.json", "w").write(json.dumps(wm, indent=1) + "\n")
print("weight map:", len(wm))
PYEOF
$PY -B code/summarize_revision_neu.py --root experiments/revision_v1 \
  --arms none,soft-visible,soft-matched,soft-free,both,low,high,fact-as-partial,found-pfa,apr-p,pasta,spatial \
  --seeds 0,13,29 --reference soft-matched --split val \
  --weight-map experiments/matrix_e_weight_map.json \
  --out experiments/matrix_e_summary_val.json
echo VAL_SUMMARY_DONE
$PY -B code/summarize_revision_neu.py --root experiments/revision_v1_test \
  --arms none,soft-visible,soft-matched,soft-free,both,low,high,fact-as-partial,found-pfa,apr-p,pasta,spatial \
  --seeds 0,13,29 --reference soft-matched --split test \
  --weight-map experiments/matrix_e_weight_map.json \
  --out experiments/matrix_e_summary_test.json
echo GATE_E_FINALIZED
