#!/bin/sh
# EDL under pair-held-out grouped CV (reviewer 1, point 13: does unseen chemistry receive larger
# epistemic variance, and does discarding high-variance predictions reduce the error?).
cd "$(dirname "$0")"
HP=$(python3 -c "import json;C=json.load(open('../configs/final.json'));d=dict(C['edl']);d.setdefault('pp',C['pp']);print(json.dumps(d))")
python3 -I run.py gcv:pair edl_pair "$HP" 0
