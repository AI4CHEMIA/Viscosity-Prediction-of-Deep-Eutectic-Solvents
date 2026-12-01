"""Uncertainty models on V_rec (training partition only).
  EDL (lambda grid), heteroscedastic deep ensemble (5 members), deep ensemble of point TS-MLPs
  (spread only), and the Bayesian mixture update (posterior predictive).  Selection of the EDL
  lambda uses a development-only probabilistic score (CRPS on V_rec); AARD is reported alongside so
  the accuracy-calibration trade-off is visible.
Hyper-parameters are read from code/configs/final.json (TS-MLP for the EDL / heteroscedastic mean
head, CR-TS-MLP + Bayesian update for the final model).  Usage: python prob_vrec.py
Writes Results/edl/prob_vrec.csv."""
import sys, os, json, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P, probabilistic as PR, adapt as AD
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
CFG = json.load(open(f"{HERE}/../configs/final.json")); ts_hp = dict(CFG["ts"], pp=CFG["pp"]); cr_hp = dict(CFG["cr"], pp=CFG["pp"]); bayes_hp = CFG["bayes"]
rec = D.load_records(); fit, val, test = D.split_dev(rec); eta = rec.eta_exp.values; y = rec.ln_eta.values
X, sc, ctx, pre = P.prepare(rec, fit, ts_hp.get("pp", {})); yv = y[val]; rows = []
cache = f"{D.ROOT}/Results/logs/models_cache"; os.makedirs(cache, exist_ok=True)


def get(name, hp, seed):
    f = f"{cache}/{name}_s{seed}.pt"; m = D.build(hp, ctx)
    if os.path.exists(f): m.load_state_dict(torch.load(f)); m.eval(); return m
    m, _, _ = D.train_one(X[fit], y[fit], sc, ctx, hp, seed, Xv=X[val], yv_eta=eta[val]); torch.save(m.state_dict(), f); return m


def add(name, dist, pred_ln, extra=None):
    s = PR.summary(dist, yv, np.exp(pred_ln), eta[val]); s.update(model=name, AARD=D.aard(eta[val], np.exp(pred_ln)), J=D.criterion(eta[val], np.exp(pred_ln)))
    if extra: s.update(extra)
    rows.append(s); print(name, {k: round(v, 4) for k, v in s.items() if k in ("AARD", "J", "NLL", "CRPS", "cov90", "cov95", "miscal_area", "spearman_var_abs_err")}, flush=True)


Xv = torch.tensor(X[val])
for lam in (0.001, 0.01, 0.1):
    hp = dict(ts_hp, model="edl", hidden_unc=[128, 128], lam=lam, ckpt="J"); m = get(f"edl_l{lam}", hp, 100)
    with torch.no_grad(): g, nu, a, b = m.nig(Xv)
    g, nu, a, b = (t.numpy().astype(float) for t in (g, nu, a, b))
    mu = g * sc.sy + sc.my; scale = np.sqrt(b * (1 + nu) / (nu * a)) * sc.sy
    add(f"EDL lambda={lam}", ("t", mu, scale, 2 * a), mu, dict(median_epistemic=float(np.median(b / (nu * (a - 1)) * sc.sy ** 2)),
                                                          median_aleatoric=float(np.median(b / (a - 1) * sc.sy ** 2))))
hh = dict(ts_hp, model="hetero", ckpt="J"); mus, vs = [], []
for s in range(5):
    m = get("hetero", hh, 100 + s)
    with torch.no_grad(): mu, var = m.dist(Xv)
    mus.append(mu.numpy() * sc.sy + sc.my); vs.append(var.numpy() * sc.sy ** 2)
mus, vs = np.array(mus), np.array(vs); mu = mus.mean(0); var = vs.mean(0) + mus.var(0)
add("Heteroscedastic deep ensemble (5)", ("normal", mu, np.sqrt(var)), mu)
ms = [get("ts_best", dict(ts_hp, ckpt="J"), s) for s in (1, 2, 3)]
mu, Pm = D.predict_ln(ms, X[val], sc); add("Deep ensemble of TS-MLP (3), spread only", ("normal", mu, Pm.std(0) + 1e-6), mu)
mc = [get("cr_best", dict(cr_hp, ckpt="J"), s) for s in (1, 2, 3)]
mu, Pm = D.predict_ln(mc, X[val], sc); add("Deep ensemble of CR-TS-MLP (3), spread only", ("normal", mu, Pm.std(0) + 1e-6), mu)
T = rec.T_K.values; u = 1000.0 / T - 1000.0 / ctx.T_ref
th0 = AD.ts_coefficients(mc, X[val])
p, v, n = AD.bayes_predict(th0, u[val], rec.mixture.values[val], u[fit], y[fit], rec.mixture.values[fit], bayes_hp)
add("CR-TS-MLP-B: Bayesian mixture update (posterior predictive)", ("normal", p, np.sqrt(v)), p, dict(memory_records_median=float(np.median(n))))
pd.DataFrame(rows).to_csv(f"{D.ROOT}/Results/edl/prob_vrec.csv", index=False)
