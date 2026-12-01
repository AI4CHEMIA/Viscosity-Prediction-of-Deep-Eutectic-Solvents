#!/bin/sh
# Loss-function study for the final TS-MLP configuration (V_rec only; three seeds each; ensemble also scored).
# Every run uses the frozen architecture/optimiser of code/configs/final.json["ts"] and changes only the loss.
# Output rows: Results/validation/dev_log.csv with names loss_<tag>.
cd "$(dirname "$0")"
BASE=$(python3 -c "import json;C=json.load(open('../configs/final.json'));d=C['ts'];d['pp']=C['pp'];[d.pop(k,None) for k in ('loss','alpha','c','delta','q','lam')];print(json.dumps(d))")
run() { python3 -I run.py vrec "loss_$1" "$(python3 -c "import json,sys;d=json.loads(sys.argv[1]);d.update(json.loads(sys.argv[2]));print(json.dumps(d))" "$BASE" "$2")" 1,2,3; }
run mse      '{"loss":"mse"}'
run mae      '{"loss":"mae"}'
run huber05  '{"loss":"huber","delta":0.05}'
run logcosh  '{"loss":"logcosh","c":0.1}'
run mix30    '{"loss":"mix","alpha":0.3,"c":0.1}'
run mix50    '{"loss":"mix","alpha":0.5,"c":0.1}'
run mix70    '{"loss":"mix","alpha":0.7,"c":0.1}'
run mix90    '{"loss":"mix","alpha":0.9,"c":0.1}'
run tail10   '{"loss":"tail","q":0.1,"lam":1.0}'
