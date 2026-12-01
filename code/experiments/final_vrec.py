"""Composition of the final predictor, decided on V_rec only (training partition; test never read).

Candidates (all trained on the fitting subset with V_rec checkpoints, seeds 1-3, cached):
  TS        TS-MLP ensemble                       CR        CR-TS-MLP ensemble
  TS+CR     equal-weight blend of the two ensembles (average of their (A, B, C) coefficients,
            identical to averaging ln eta because both heads are linear in the coefficients)
  X-B       candidate X followed by the Bayesian mixture update (adapt.bayes_predict), memory =
            fitting-subset records of the same mixture; grid over (se, sA, sB, sC)
Selection: the pre-declared criterion J = AARD + 0.1 CVaR1% on V_rec.
Writes Results/validation/final_composition_vrec.csv and the full grids adapt_grid_<cand>.csv.
Usage: python final_vrec.py '<TS hp json>' '<CR hp json>'"""
import sys, os, json, itertools, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P, adapt as A
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
hp_ts, hp_cr = json.loads(sys.argv[1]), json.loads(sys.argv[2])
rec = D.load_records(); fit, val, test = D.split_dev(rec); eta = rec.eta_exp.values; y = rec.ln_eta.values
cache = f"{D.ROOT}/Results/logs/models_cache"; os.makedirs(cache, exist_ok=True)


def members(tag, hp, seeds=(1, 2, 3)):
    X, sc, ctx, pre = P.prepare(rec, fit, hp.get("pp", {})); ms = []
    for s in seeds:
        f = f"{cache}/{tag}_s{s}.pt"; m = D.build(hp, ctx)
        if os.path.exists(f): m.load_state_dict(torch.load(f)); m.eval()
        else: m, _, _ = D.train_one(X[fit], y[fit], sc, ctx, dict(hp, ckpt="J"), s, Xv=X[val], yv_eta=eta[val]); torch.save(m.state_dict(), f)
        ms.append(m)
    return ms, X, ctx


ts, Xt, ctx = members("ts_best", hp_ts); cr, Xc, ctx_c = members("cr_best", hp_cr)
assert abs(ctx.T_ref - ctx_c.T_ref) < 1e-9
u = 1000.0 / rec.T_K.values - 1000.0 / ctx.T_ref; mix = rec.mixture.values
TH = {"TS": A.ts_coefficients(ts, Xt[val]), "CR": A.ts_coefficients(cr, Xc[val])}
TH["TS+CR"] = 0.5 * (TH["TS"] + TH["CR"])
phi = np.stack([np.ones(len(val)), u[val], u[val] ** 2], 1)
rows = []
for cand, th in TH.items():
    p = np.exp((phi * th).sum(1)); rows.append(dict(candidate=cand, update="none", **D.metrics(eta[val], p), J=D.criterion(eta[val], p)))
    grid = []
    for se, sA, sB, sC in itertools.product([0.02, 0.03, 0.05, 0.08], [0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0], [0.01, 0.02, 0.05, 0.1, 0.3, 1.0], [0.05, 0.1, 0.3, 1.0, 3.0]):
        hb = dict(se=se, sA=sA, sB=sB, sC=sC); pb, v, n = A.bayes_predict(th, u[val], mix[val], u[fit], y[fit], mix[fit], hb)
        grid.append(dict(se=se, sA=sA, sB=sB, sC=sC, **D.metrics(eta[val], np.exp(pb)), J=D.criterion(eta[val], np.exp(pb))))
    G = pd.DataFrame(grid).sort_values("J"); G.to_csv(f"{D.ROOT}/Results/validation/adapt_grid_{cand.replace('+', '_')}.csv", index=False)
    b = G.iloc[0]; rows.append(dict(candidate=cand + "-B", update=json.dumps({k: float(b[k]) for k in ("se", "sA", "sB", "sC")}),
                                    **{k: b[k] for k in D.metrics(eta[val], eta[val])}, J=b.J))
R = pd.DataFrame(rows); R.to_csv(f"{D.ROOT}/Results/validation/final_composition_vrec.csv", index=False)
print(R[["candidate", "update", "AARD", "MedARD", "CVaR1", "MaxARD", "J", "over20", "over30"]].round(3).to_string(index=False))
