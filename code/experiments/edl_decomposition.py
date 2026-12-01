"""Behavioural checks of the EDL variance components (reviewer 1, point 12); training partition only.

The Normal-Inverse-Gamma head gives model-derived components
    aleatoric  E[sigma^2] = beta / (alpha - 1),     epistemic  Var[mu] = beta / (nu (alpha - 1)).
They are not validated estimates of physical noise or model uncertainty.  Four controlled
experiments test whether they at least respond in the expected direction:
  1. reduced training data      fitting subset subsampled to 25 % and 50 % of its mixtures
                                -> epistemic component on V_rec should increase;
  2. controlled label noise     N(0, s^2) added to ln eta of the fitting records, s = 0.10, 0.20
                                -> aleatoric component should increase by roughly s^2;
  3. initialisation             three seeds of the reference model -> spread of the medians and
                                rank agreement (Spearman) of per-record components;
  4. repeated measurements      mixtures measured at the same temperature by different sources in the
                                training partition: inter-source variance of ln eta vs the model's
                                aleatoric component on those records.
Regularisation sensitivity (lambda) is in prob_vrec.py.
Writes Results/edl/edl_decomposition_checks.csv and edl_replicates.csv.
Usage: python edl_decomposition.py '<EDL hp json incl. pp>'"""
import sys, os, json, numpy as np, pandas as pd, torch, warnings
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
hp = json.loads(sys.argv[1]); OUT = f"{D.ROOT}/Results/edl"; os.makedirs(OUT, exist_ok=True)
rec = D.load_records(); fit, val, test = D.split_dev(rec); eta = rec.eta_exp.values; y = rec.ln_eta.values
X, sc, ctx, pre = P.prepare(rec, fit, hp.get("pp", {}))      # preprocessing fixed on the full fitting subset
cache = f"{D.ROOT}/Results/logs/models_cache"


def run(tag, rows, yfit, seed):
    f = f"{cache}/edldec_{tag}_s{seed}.pt"; m = D.build(hp, ctx)
    if os.path.exists(f): m.load_state_dict(torch.load(f)); m.eval()
    else: m, _, _ = D.train_one(X[rows], yfit, sc, ctx, dict(hp, ckpt="J"), seed, Xv=X[val], yv_eta=eta[val]); torch.save(m.state_dict(), f)
    with torch.no_grad(): g, nu, a, b = (t.numpy().astype(float) for t in m.nig(torch.tensor(X)))
    return g * sc.sy + sc.my, b / (nu * (a - 1)) * sc.sy ** 2, b / (a - 1) * sc.sy ** 2


rows = []; ref = {}
def add(exp, level, seed, out):
    mu, ep, al = out; pv = np.exp(mu[val])
    rows.append(dict(experiment=exp, level=level, seed=seed, V_rec_AARD=D.aard(eta[val], pv),
                     median_epistemic_Vrec=float(np.median(ep[val])), median_aleatoric_Vrec=float(np.median(al[val])),
                     median_aleatoric_fit=float(np.median(al[fit])), spearman_epistemic_vs_reference=float(spearmanr(ep[val], ref["ep"]).correlation) if ref else 1.0,
                     spearman_aleatoric_vs_reference=float(spearmanr(al[val], ref["al"]).correlation) if ref else 1.0))
    print(rows[-1], flush=True)


base = run("ref", fit, y[fit], 100); ref = dict(ep=base[1][val], al=base[2][val]); add("reference", "100% data, no added noise", 100, base)
for s in (101, 102): add("initialisation", "100% data, no added noise", s, run("ref", fit, y[fit], s))
mixes = np.array(sorted(set(rec.mixture.values[fit]))); rng = np.random.default_rng(7)
for frac in (0.5, 0.25):
    keep = set(rng.choice(mixes, int(round(frac * len(mixes))), replace=False)); r_ = fit[np.isin(rec.mixture.values[fit], list(keep))]
    add("reduced data", f"{int(frac * 100)}% of fitting mixtures ({len(r_)} records)", 100, run(f"frac{frac}", r_, y[r_], 100))
for s_n in (0.10, 0.20):
    yn = y[fit] + np.random.default_rng(11).normal(0, s_n, len(fit))
    add("label noise", f"added N(0, {s_n:.2f}^2) to ln eta (expected +{s_n ** 2:.4f})", 100, run(f"noise{s_n}", fit, yn, 100))
pd.DataFrame(rows).to_csv(f"{OUT}/edl_decomposition_checks.csv", index=False)

# repeated measurements (same mixture, same temperature, different sources) inside the training partition
tr = np.r_[fit, val]; d = rec.iloc[tr].assign(Tr=rec.T_K.values[tr].round(1), al=base[2][tr], ep=base[1][tr])
g = d.groupby(["mixture", "Tr"]).agg(n=("ln_eta", "size"), n_sources=("Ref", "nunique"), var_between=("ln_eta", "var"),
                                     aleatoric_mean=("al", "mean"), epistemic_mean=("ep", "mean")).reset_index()
g = g[(g.n > 1) & (g.n_sources > 1)]; g.to_csv(f"{OUT}/edl_replicates.csv", index=False)
print("replicate groups", len(g), "median inter-source var", g.var_between.median(), "median model aleatoric", g.aleatoric_mean.median(),
      "spearman", spearmanr(g.var_between, g.aleatoric_mean).correlation)
