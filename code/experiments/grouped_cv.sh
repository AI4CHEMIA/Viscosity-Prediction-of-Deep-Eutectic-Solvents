#!/bin/sh
# Grouped validation inside the training partition (reviewers 1 and 3: leave-system-out, pair / HBA /
# HBD hold-outs, source-held-out).  The feature preprocessor is refitted inside every fold
# (pipeline.prepare on the fold's training rows).  Hyper-parameters are read from code/configs/final.json.
# Usage: sh grouped_cv.sh [groupings...]      (default: mixture pair HBA HBD Ref)
cd "$(dirname "$0")"
hp() { python3 -c "import json,sys;C=json.load(open('../configs/final.json'));d=dict(C[sys.argv[1]]);d.setdefault('pp',C['pp']);d.setdefault('model',sys.argv[1]);print(json.dumps(d))" "$1"; }
GROUPS=${*:-"mixture pair HBA HBD Ref"}
for G in $GROUPS; do
  python3 -I run.py "gcv:$G" ts_final "$(hp ts)" 0
  python3 -I run.py "gcv:$G" cr_final "$(hp cr)" 0
  python3 -I run.py "gcv:$G" cat_final "$(hp cat)" 0
done
