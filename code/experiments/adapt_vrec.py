"""Evaluate the mixture-level Bayesian update on V_rec (training partition only).
Prior: TS-MLP ensemble trained on the fitting subset (members cached).  Memory: fitting-subset
records of the same mixture.  Grid over the noise scale se and prior widths (sA, sB, sC); results to
Results/validation/adapt_grid_<name>.csv.
Usage: python adapt_vrec.py <name> '<json TS hp>' <seeds>"""
import sys, os, json, itertools, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P, adapt as A
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
name, hp = sys.argv[1], json.loads(sys.argv[2]); seeds = [int(s) for s in sys.argv[3].split(",")]
rec = D.load_records(); fit, val, test = D.split_dev(rec); eta = rec.eta_exp.values; y = rec.ln_eta.values
X, sc, ctx, pre = P.prepare(rec, fit, hp.get("pp", {}))
cache = f"{D.ROOT}/Results/logs/models_cache"; os.makedirs(cache, exist_ok=True); ms = []
for s in seeds:
    f = f"{cache}/{name}_s{s}.pt"
    if os.path.exists(f):
        m = D.build(hp, ctx); m.load_state_dict(torch.load(f)); m.eval()
    else:
        m, _, _ = D.train_one(X[fit], y[fit], sc, ctx, hp, s, Xv=X[val], yv_eta=eta[val]); torch.save(m.state_dict(), f)
    ms.append(m)
T = rec.T_K.values; u = 1000.0 / T - 1000.0 / ctx.T_ref
th0 = A.ts_coefficients(ms, X[val])
base = np.exp(D.predict_ln(ms, X[val], sc)[0])
rows = [dict(se=np.nan, sA=np.nan, sB=np.nan, sC=np.nan, **{k: v for k, v in D.metrics(eta[val], base).items()}, J=D.criterion(eta[val], base))]
for se, sA, sB, sC in itertools.product([0.03, 0.05, 0.08], [0.05, 0.1, 0.2, 0.5, 1.0], [0.02, 0.05, 0.1, 0.3, 1.0], [0.05, 0.1, 0.3, 1.0, 3.0]):
    hpb = dict(se=se, sA=sA, sB=sB, sC=sC)
    p, v, n = A.bayes_predict(th0, u[val], rec.mixture.values[val], u[fit], y[fit], rec.mixture.values[fit], hpb)
    pe = np.exp(p); rows.append(dict(se=se, sA=sA, sB=sB, sC=sC, **D.metrics(eta[val], pe), J=D.criterion(eta[val], pe)))
R = pd.DataFrame(rows); R.to_csv(f"{D.ROOT}/Results/validation/adapt_grid_{name}.csv", index=False)
print("prior only:", R.iloc[0][["AARD", "CVaR1", "MaxARD", "J"]].round(3).to_dict())
print(R.iloc[1:].sort_values("J").head(8)[["se", "sA", "sB", "sC", "AARD", "MedARD", "CVaR1", "MaxARD", "J", "over20"]].round(3).to_string(index=False))
