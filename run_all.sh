#!/bin/sh
# Reproduce revision 3 end to end (CPU; about 8-10 h on 2 cores).  Every step before
# "TEST EVALUATION" uses the training partition only.  Steps marked (opt) are analyses that do not
# change the final model.
set -e
cd "$(dirname "$0")"
export THREADS=1
# 1. featurisation (label-free)
python3 code/featurization/01_build_records.py
python3 code/featurization/02_audit_structures.py
python3 code/featurization/03_compute_descriptors.py
# 2. development on the training partition (V_rec = record-level validation subset)
python3 code/experiments/run.py vrec tempfit_quad '{"model":"tempfit","form":"quad"}'
SAMPLER_SEED=2026 python3 code/experiments/tune.py ts 25
SAMPLER_SEED=2026 python3 code/experiments/tune.py cr 16
SAMPLER_SEED=2026 python3 code/experiments/tune.py xgb 25
SAMPLER_SEED=2026 python3 code/experiments/tune.py rf 10
SAMPLER_SEED=2026 python3 code/experiments/tune.py cat 14
sh code/experiments/loss_study.sh                                   # (opt) loss-function study
python3 code/experiments/final_vrec.py "$(python3 -c "import json;C=json.load(open('code/configs/final.json'));d=dict(C['ts']);d['pp']=C['pp'];print(json.dumps(d))")" \
                                       "$(python3 -c "import json;C=json.load(open('code/configs/final.json'));d=dict(C['cr']);d['pp']=C['pp'];print(json.dumps(d))")"
python3 code/experiments/prob_vrec.py
python3 code/experiments/calibrate_posterior.py
sh code/experiments/grouped_cv.sh mixture
python3 code/experiments/ood_route.py ts_final cr_final
# 3. final models (fitting subset; checkpoints on V_rec) and freezing
python3 code/train_all.py
python3 code/evaluation/freeze.py
# 4. TEST EVALUATION (the only step that reads test labels)
python3 code/evaluation/evaluate_test.py
# 5. analyses and figures
python3 code/analysis/shap_analysis.py
python3 code/analysis/physical_checks.py
sh code/experiments/grouped_cv.sh pair HBA HBD Ref                  # (opt)
sh code/experiments/edl_pair_holdout.sh                             # (opt)
sh code/experiments/capacity.sh                                     # (opt)
PP_FULL='{"k_hba":10,"k_hbd":20,"k_gc":40}' bash code/experiments/ablation.sh "$(python3 -c "import json;print(json.dumps(json.load(open('code/configs/final.json'))['ts']))")"   # (opt)
python3 code/experiments/edl_decomposition.py "$(python3 -c "import json;C=json.load(open('code/configs/final.json'));d=dict(C['edl']);d['pp']=C['pp'];print(json.dumps(d))")"   # (opt)
python3 code/experiments/summarize_gcv.py
python3 code/analysis/figures.py
python3 code/analysis/key_numbers.py
python3 code/evaluation/sanity_check.py
