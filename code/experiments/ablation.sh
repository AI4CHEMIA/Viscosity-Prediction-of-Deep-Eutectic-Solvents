#!/usr/bin/env bash
# Input-group ablation (reviewer 1, point 19) with the final TS-MLP hyper-parameters, under the same
# leakage-free pipeline: record-level validation (V_rec) and pair-held-out grouped CV (preprocessor
# refitted in every fold); A5 (the final input set) under pair hold-out is ts_final of grouped_cv.sh.
# Usage: bash ablation.sh '<TS hp json WITHOUT the "pp" key>'
set -euo pipefail
cd "$(dirname "$0")"; H="$1"
declare -A CFG=(
  [A1_T_x]='{"k_hba":0,"k_hbd":0,"k_gc":0,"drop":["MW_HBA","MW_HBD","type_I","type_II","type_III","type_IV","type_V"]}'
  [A2_T_x_MW_class]='{"k_hba":0,"k_hbd":0,"k_gc":0}'
  [A3_plus_GCcounts]='{"k_hba":0,"k_hbd":0,"k_gc":40}'
  [A4_plus_Mordred2D]='{"k_hba":10,"k_hbd":20,"k_gc":0}'
  [A5_full]="$(python3 -c "import json,sys; print(json.dumps(json.loads(sys.argv[1])))" "$PP_FULL")"
  [A6_full_minus_class]="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['drop']=['type_I','type_II','type_III','type_IV','type_V']; print(json.dumps(d))" "$PP_FULL")"
  [A7_full_plus_3D]="$(python3 -c "import json,sys; d=json.loads(sys.argv[1]); d['k_hba3d']=10; d['k_hbd3d']=20; print(json.dumps(d))" "$PP_FULL")"
)
mkdir -p ../../Results/logs/locks
for k in A1_T_x A2_T_x_MW_class A3_plus_GCcounts A4_plus_Mordred2D A5_full A6_full_minus_class A7_full_plus_3D; do
  mkdir "../../Results/logs/locks/abl_$k" 2>/dev/null || continue     # lets two workers share the list
  HP=$(python3 -c "import json,sys; h=json.loads(sys.argv[1]); h['pp']=json.loads(sys.argv[2]); print(json.dumps(h))" "$H" "${CFG[$k]}")
  python3 -I run.py vrec "abl_$k" "$HP" 0
  [ "$k" = A5_full ] || python3 -I run.py gcv:pair "abl_$k" "$HP" 0    # A5 = ts_final in grouped_cv.sh
done
