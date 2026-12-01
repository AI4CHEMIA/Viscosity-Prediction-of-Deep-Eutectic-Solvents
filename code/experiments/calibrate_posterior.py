"""Variance calibration of the final model's posterior predictive distribution (V_rec only).
The noise scale se of the Bayesian mixture update is chosen for the MEAN (criterion J); used as a
predictive variance it is too narrow.  A single inflation factor kappa (scale = kappa * sd_post) and the
tail weight (Gaussian or Student-t with df in {2.5, 3, 4, 6, 10}) are chosen by minimising the negative
log-likelihood of ln eta on V_rec; coverage before and after is reported.  Writes Results/edl/posterior_calibration.csv and stores kappa in code/configs/final.json."""
import sys, os, json, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P, probabilistic as PR, adapt as AD
CFG = json.load(open(f"{HERE}/../configs/final.json")); hp = dict(CFG["cr"], pp=CFG["pp"])
rec = D.load_records(); fit, val, test = D.split_dev(rec); y = rec.ln_eta.values; eta = rec.eta_exp.values
X, sc, ctx, pre = P.prepare(rec, fit, hp["pp"]); ms = []
for s in (1, 2, 3):
    m = D.build(hp, ctx); m.load_state_dict(torch.load(f"{D.ROOT}/Results/logs/models_cache/cr_best_s{s}.pt")); m.eval(); ms.append(m)
u = 1000.0 / rec.T_K.values - 1000.0 / ctx.T_ref; mix = rec.mixture.values
p, v, n = AD.bayes_predict(AD.ts_coefficients(ms, X[val]), u[val], mix[val], u[fit], y[fit], mix[fit], CFG["bayes"])
rows = []
for df in (2.5, 3, 4, 6, 10, np.inf):
    for k in np.round(np.arange(0.5, 4.01, 0.05), 2):
        d = ("normal", p, k * np.sqrt(v)) if np.isinf(df) else ("t", p, k * np.sqrt(v), np.full(len(p), df))
        s_ = PR.summary(d, y[val]); s_["kappa"] = k; s_["df"] = df; rows.append(s_)
R = pd.DataFrame(rows); best = R.loc[R.NLL.idxmin()]; R.to_csv(f"{D.ROOT}/Results/edl/posterior_calibration.csv", index=False)
show = ["df", "kappa", "NLL", "CRPS", "cov50", "cov68", "cov90", "cov95", "miscal_area"]
print("uncalibrated:"); print(R[(R.df == np.inf) & (R.kappa == 1.0)][show].round(4).to_string(index=False))
print("best per df:"); print(R.loc[R.groupby("df").NLL.idxmin()][show].round(4).to_string(index=False))
CFG["posterior_kappa"] = float(best.kappa); CFG["posterior_df"] = None if np.isinf(best.df) else float(best.df)
json.dump(CFG, open(f"{HERE}/../configs/final.json", "w"), indent=1); print("chosen", CFG["posterior_kappa"], CFG["posterior_df"])
