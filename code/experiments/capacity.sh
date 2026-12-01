#!/bin/sh
# Capacity check (reviewer 1, point 16): TS-MLP width at fixed depth 2, all other settings frozen,
# (width 448 is the final setting), record-level validation (V_rec) and pair-held-out grouped CV (preprocessor refitted per fold).
cd "$(dirname "$0")"
for W in 64 128 256 448; do
  HP=$(python3 -c "import json,sys;C=json.load(open('../configs/final.json'));d=C['ts'];d['pp']=C['pp'];d['hidden']=[int(sys.argv[1])]*2;print(json.dumps(d))" $W)
  python3 -I run.py vrec "cap_w$W" "$HP" 0
  [ "$W" = 448 ] || python3 -I run.py gcv:pair "cap_w$W" "$HP" 0   # width 448 = ts_final in grouped_cv.sh
done
