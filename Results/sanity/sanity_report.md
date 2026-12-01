# Sanity report

| check | result | details |
|---|---|---|
| 1 data integrity | PASS | {"n": 2229, "GC_AARD_training": 8.118, "GC_AARD_test": 8.639, "note": "Yu et al. report 8.12 % (training) and 8.64 % (test)"} |
| 1b GC reproduces publication | PASS | {} |
| 2 partition disjoint and stored | PASS | {"n_fit": 1208, "n_val": 278, "n_test": 743} |
| 3a preprocessing independent of test labels | PASS | {"sets": ["a10_d20_gc40", "a20_d40_gc20"]} |
| 3b test predictions independent of test labels | PASS | {"max_abs_diff_ln": {"TS-MLP": 0.0, "CR-TS-MLP": 0.0, "Plain-MLP": 0.0, "XGBoost": 0.0, "CR-TS-MLP-B (final)": 0.0}} |
| 5 reproducibility of stored test predictions (max |diff| in % of eta) | PASS | {"max_rel_diff_pct": {"TS-MLP": 6.5403988377224065e-06, "CR-TS-MLP": 5.5778952280567915e-06, "Plain-MLP": 5.610432821634795e-06, "XGBoost": 6.848672462382917e-06, "CR-TS-MLP-B (final)": 2.2312974764306104e-14}} |
| 4 frozen artefacts unchanged since the test evaluation | PASS | {"files": 12, "changed": []} |
| 6 metrics recomputed from per-record predictions (tolerance 1e-4 percentage points; float32 network outputs) | PASS | {"max_abs_metric_diff": 4.781087241667592e-06, "max_identity_error_ARD": 1.3677947663381929e-13, "max_identity_error_RMSE2_over_1mR2": 5.10702591327572e-14} |
| 7 numbers shown in figures equal the tables | PASS | {"n_numbers": 33, "mismatches": {}} |
| 8 overlap of the test partition with training (reported, not a pass criterion) | PASS | {"test_records": 743, "mixture_seen": 731, "pair_seen_new_composition": 11, "components_seen_new_pair": 1, "new_component": 0, "pair_seen_any": 742, "components_in_test": 96, "components_in_test_not_in_training": 0} |

**All checks passed: True**
