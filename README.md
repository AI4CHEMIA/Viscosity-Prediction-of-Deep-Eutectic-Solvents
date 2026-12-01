# Viscosity of deep eutectic solvents: leakage-free deep learning vs the group-contribution model (revision 3)

Code, data, trained models and results for the manuscript *Interpretable, Uncertainty-Aware Viscosity
Prediction of Deep Eutectic Solvents via Deep Learning with Physicochemically Informed Featurisation*
(revision 3). The current manuscript, Supporting Information and reviewer response are in `docs/`.

* **Metric.** AARD and maximum ARD are computed on viscosity η (mPa·s) after back-transformation,
  ARD = 100|η_pred − η_exp|/η_exp, as Eq. 9 of Yu et al. (2022, *AIChE J.*, doi:10.1002/aic.17744). R², RMSE and MAE are on ln(η/mPa·s).
* **Benchmark.** The 2,229 records and the record-level training (1,486) / test (743) partition of Yu
  et al., Table S1. No record is removed. Results are also given for the 737 test records retained in revision 2.
* **GC model.** Scored per record from the η_cal column of Yu et al., Table S1, on identical records
  (reproduces the published 8.12% training / 8.64% test).
* **Protocol.** Every preprocessing statistic, descriptor ranking, hyper-parameter, routing rule and
  model is fixed on the training partition only (fitting subset 1,208 records; validation subset
  V_rec 278 records). The test partition is scored once by `code/evaluation/evaluate_test.py` after
  the models and configuration are frozen (`Results/test/FROZEN.sha256`).

## Headline results (test partition, evaluated once)

| Model | AARD 743 (%) | Max ARD 743 (%) | AARD 737 (%) | Max ARD 737 (%) | Median ARD 743 (%) | ARD > 30% (records, 743) |
|---|---|---|---|---|---|---|
| **CR-TS-MLP-B (final)** | **4.47** | 94.7 | **4.31** | 49.6 | 1.92 | 7 |
| TS-MLP ensemble | 4.67 | 96.9 | 4.50 | 40.8 | 2.21 | 7 |
| TS/CR blend | 4.80 | 94.5 | 4.64 | 41.9 | 2.36 | 7 |
| CR-TS-MLP ensemble | 5.28 | 90.2 | 5.14 | 53.2 | 2.86 | 9 |
| Heteroscedastic ensemble | 5.32 | 97.3 | 5.13 | 75.8 | 2.71 | 11 |
| Plain MLP | 5.91 | 95.3 | 5.74 | 42.4 | 3.26 | 10 |
| EDL (λ = 0.001) | 6.52 | 226.9 | 6.30 | 226.9 | 3.30 | 15 |
| CatBoost | 7.50 | 92.3 | 7.22 | 53.2 | 4.69 | 24 |
| **GC model (Yu et al.)** | **8.64** | 33.9 | **8.62** | 33.9 | 7.03 | 5 |
| XGBoost | 8.87 | 101.2 | 8.61 | 101.2 | 5.62 | 26 |
| Random forest | 17.07 | 115.7 | 16.71 | 115.7 | 11.81 | 130 |
| Per-mixture T-correlation (731 records with training data of the same mixture) | 4.02 | 49.5 | 3.94 | 49.5 | 1.24 | 8 |

On the 743 test samples, the mean paired difference in ARD between CR-TS-MLP-B and GC was
−4.17 percentage points, and CR-TS-MLP-B had the lower error in 74.2% of cases. The 95% interval
was −4.93 to −3.40 from 20,000 bootstrap draws across 242 mixture clusters. The intervals from
resampling pairs and sources were −4.98 to −3.34 and −5.04 to −3.10, respectively. Nominal 90%
and 95% predictive intervals covered 84.5% and 91.9% of test samples. CRPS was 0.0387 on the
log-viscosity scale. See `Results/key_numbers.md`.

Of the 743 test samples, 731 share a mixture with the training partition. Among those, 48 repeat
a training temperature, 510 are at new temperatures within the measured range and 173 are outside
it. On these 731 samples, the per-mixture temperature fit gave 4.02% AARD, compared with 4.21%
for CR-TS-MLP-B and 8.62% for GC. For grouped cross-validation within the training partition,
the three base models had median out-of-fold ARDs of approximately 11–16% for mixture holdout,
22–28% for pair holdout and 31–52% for component-role holdout (Figure 7 and Table S3).

## Models

| Name | What it is | File |
|---|---|---|
| TS-MLP | MLP (2 × 448) maps all non-temperature inputs to (A, B, C); ln η = A + B u + C u², u = 1000/T − 1000/318.45 K. 10 members. | `Model/TS-MLP.pt` |
| CR-TS-MLP | θ = x θ_HBA + (1 − x) θ_HBD + x(1 − x)[G₀ + G₁(2x − 1)] for θ ∈ {A, B, C}; component networks 2 × 64 (HBA), 2 × 256 (HBD), interaction 2 × 128. 10 members. | `Model/CR-TS-MLP.pt` |
| **CR-TS-MLP-B (final)** | CR-TS-MLP coefficients updated by Bayesian linear regression on the training records of the same mixture (s_e 0.03, s_A 0.05, s_B 0.02, s_C 0.3); Student-t predictive (ν = 2.5, κ = 1.0). Mixtures without training data: model and multiplicative correction of their novelty class from mixture-held-out CV (`code/configs/ood_route.json`). | `code/lib/adapt.py`, `code/evaluation/evaluate_test.py` |
| EDL, heteroscedastic ensemble, plain MLP, XGBoost, random forest, CatBoost | Baselines under the same protocol | `Model/` |

The selected temperature-structured point models use L = 0.7⟨r²⟩/c² + 0.3⟨|r|⟩/c, with log-residual
r and c = 0.1 (loss study in `Results/validation/dev_log.csv`, rows `loss_*`). Their selection
criterion is J = AARD + 0.1 CVaR₁% on V_rec.

## Repository layout

```
Dataset/raw/                Table S1 of Yu et al. and the raw dataset of revision 1
Dataset/compounds/          curated SMILES (111 compounds), structure audit, GC group columns
Dataset/descriptors/        Mordred 2D (1,613) and 3D-only (213) descriptors, conformer log, versions
Dataset/records.csv         2,229 records: ids, set, components, x, T, η_exp, η_GC, mixture/pair keys, GC counts
code/featurization/         01 records, 02 structure audit, 03 descriptors (label-free)
code/lib/                   features (leakage-free preprocessor), pipeline, models/training/metrics, Bayesian update, probabilistic metrics
code/experiments/           development on the training partition: run.py (V_rec and grouped CV), tune.py (Optuna),
                            loss_study.sh, final_vrec.py, prob_vrec.py, calibrate_posterior.py, ood_route.py,
                            grouped_cv.sh, ablation.sh, capacity.sh, edl_decomposition.py, edl_pair_holdout.sh, summarize_gcv.py
code/configs/               final.json (frozen settings), ood_route.json
code/train_all.py           trains every final model (fitting subset; checkpoints on V_rec)
code/predict.py             command-line prediction with the frozen final model (interval + domain flag)
code/evaluation/            freeze.py, evaluate_test.py, report_comparisons.py, sanity_check.py
code/analysis/              shap_analysis.py, physical_checks.py, figures.py, manuscript_figures.py, key_numbers.py
Model/                      preprocessors.json, model_index.json, all ensembles (state dicts of every member), tree models
Results/validation/         dev_log.csv (every V_rec run), tuning_*.csv (every trial), composition study, member logs, learning curves
Results/grouped_cv/         gcv_log.csv, out-of-fold predictions per grouping and model, routing table, summary
Results/test/               per-record predictions, model metrics, matched GC and temperature-overlap tables, calibration, summary.json, FROZEN.sha256
Results/edl/, shap/, physical/, sanity/   uncertainty, attribution, plausibility and sanity results
Figures/                    Figures 1–7 and S1–S10 (PNG and PDF), plus the separate graphical abstract
docs/                       Manuscript(1).docx, Supporting Material(1).docx, Response(4).docx
```

## Predict

```
python code/predict.py "Choline chloride" "Ethylene glycol" 0.333 III 298.15 313.15
```
prints η, the 95% predictive interval, the novelty class of the mixture and an out-of-domain flag.

## Reproduce

```
pip install -r requirements.txt
sh run_all.sh            # about 8–10 h on 2 CPU cores
```

`run_all.sh` lists the steps in order. Seeds: split 2026, grouped folds 7, network members 100–109
(final) and 1–3 (development), Optuna sampler `SAMPLER_SEED=2026` (the TS-MLP, XGBoost, random-forest
and CatBoost searches of this release used time-based sampler seeds; every trial is logged).
Results are deterministic on CPU for a given seed (`loss_mix70` reproduces `verify_t15` exactly).

### Rebuild figures and tables from the saved results

```sh
python code/analysis/figures.py --output-dir RebuiltFigures
python code/evaluation/report_comparisons.py
python code/analysis/key_numbers.py
```

The figure IDs follow the current manuscript (Figures 1–7) and Supporting Information
(Figures S1–S10). Pass IDs to render a subset, for example
`python code/analysis/figures.py Fig2 FigS4 --output-dir RebuiltFigures`. The render includes
the graphical abstract as a separate asset. The PNGs in `Figures/` for the numbered figures are
the images embedded in the Word documents. The plotting scripts generate the panels from the
included data and saved numerical results. Matching fonts are Liberation Sans, DejaVu Serif
and DejaVu Sans.

`report_comparisons.py` regenerates the matched GC comparison and temperature-overlap table in
`Results/test/`. It also records the mixture, pair and source cluster bootstrap intervals in
`summary.json` using 20,000 draws with seed 20261123.

## Disclosure on test use

The test partition was scored in revisions 1, 2 and 3 of this work. Revision 3 changes the
featurisation, model and protocol. The test evaluation used predictions made after `freeze.py`
recorded the checksums for the models and configurations. The archived sanity checks
(`Results/sanity/sanity_report.md`) verify the checksums, check that the predictions are invariant
to test-label randomisation, and independently recompute the main metrics from individual predictions.

## Benchmark reference

Dataset and GC model: Yu et al., *AIChE J.* 2022, doi:10.1002/aic.17744 (full reference in the manuscript).
