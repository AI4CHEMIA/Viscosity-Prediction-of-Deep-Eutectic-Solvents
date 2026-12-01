"""Predict DES viscosity with the frozen final model (CR-TS-MLP-B) for components in the curated list.

Usage:
  python code/predict.py "Choline chloride" "Ethylene glycol" 0.333 III 298.15 [313.15 ...]
Prints eta (mPa s), the 95% predictive interval and the novelty class of the mixture relative to the
training partition.  Components must appear in Dataset/compounds/compounds_smiles.csv; their GC group
counts are taken from Yu et al.'s Table S1 (either role).  Predictions for mixtures without training
data, and above all for components never seen in training, are outside the domain the model was
validated for (grouped CV: Results/grouped_cv/) and are flagged."""
import sys, os, json, numpy as np, pandas as pd, torch, warnings
from scipy import stats
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "lib"))
import desvisc as D, pipeline as P, adapt as AD
from features import candidate_matrix

CFG = json.load(open(f"{HERE}/configs/final.json")); ROUTE = json.load(open(f"{HERE}/configs/ood_route.json"))
INDEX = json.load(open(f"{D.ROOT}/Model/model_index.json")); PPJ = json.load(open(f"{D.ROOT}/Model/preprocessors.json"))
rec = D.load_records(); tr = np.where(rec.Set.values == "training")[0]


def query_records(hba, hbd, x, typ, temps):
    gcols = [c for c in rec.columns if c.startswith("gc")]
    def counts(name):
        r = rec[rec.HBA == name]
        if len(r): return {c[4:]: r.iloc[0][c] for c in gcols if c.startswith("gcA")}
        r = rec[rec.HBD == name]
        if len(r): return {c[4:]: r.iloc[0][c] for c in gcols if c.startswith("gcD")}
        raise SystemExit(f"unknown component: {name}")
    ca, cd = counts(hba), counts(hbd)
    rows = []
    for T in temps:
        d = dict(rid=-1, Type=typ, HBA=hba, HBD=hbd, x_HBA=x, x_HBD=1 - x, T_K=T, Set="query", Ref="query", eta_exp=np.nan, eta_GC=np.nan,
                 mixture=f"{hba} | {hbd} | x={round(x, 4)}", pair=f"{hba} | {hbd}")
        d.update({f"gcA_{k}": v for k, v in ca.items()}); d.update({f"gcD_{k}": v for k, v in cd.items()}); rows.append(d)
    return pd.DataFrame(rows)


def ensemble(name, C):
    d = PPJ["sets"][INDEX[name]["pp"]]
    from features import Preprocessor
    pre = Preprocessor.from_dict(d["preprocessor"]); sc = D.Scaler.from_dict(d["scaler"]); ctx = D.Ctx(pre.columns, sc)
    X = sc.x(pre.transform(C).values); b = torch.load(f"{D.ROOT}/Model/{name}.pt", weights_only=False); ms = []
    for st in b["states"]:
        m = D.build(b["hp"], ctx); m.load_state_dict(st); m.eval(); ms.append(m)
    return ms, X, sc, ctx


def predict(hba, hbd, x, typ, temps):
    q = query_records(hba, hbd, x, typ, temps); C = candidate_matrix(q, D.ROOT)
    ts, Xt, sct, ctx = ensemble("TS-MLP", C); cr, Xc, scc, _ = ensemble("CR-TS-MLP", C)
    L = {"TS-MLP": D.predict_ln(ts, Xt, sct)[0], "CR-TS-MLP": D.predict_ln(cr, Xc, scc)[0]}; L["TS+CR"] = 0.5 * (L["TS-MLP"] + L["CR-TS-MLP"])
    TH = {"TS": AD.ts_coefficients(ts, Xt), "CR": AD.ts_coefficients(cr, Xc)}; TH["TS+CR"] = 0.5 * (TH["TS"] + TH["CR"])
    u = 1000.0 / q.T_K.values - 1000.0 / ctx.T_ref; mix = q.mixture.values
    u_m = 1000.0 / rec.T_K.values[tr] - 1000.0 / ctx.T_ref
    p, v, n = AD.bayes_predict(TH[CFG["final"]["prior"]], u, mix, u_m, rec.ln_eta.values[tr], rec.mixture.values[tr], CFG["bayes"])
    nov = D.novelty(pd.concat([rec, q], ignore_index=True), tr, np.arange(len(rec), len(rec) + len(q)))
    seen = nov == "seen_mixture"
    R = lambda c: ROUTE.get(c, dict(model="CR-TS-MLP", shift=0.0, robust_sd=0.0))
    mu = np.where(seen, p, [L[R(c)["model"]][i] + R(c)["shift"] for i, c in enumerate(nov)])
    sc_ = np.where(seen, CFG["posterior_kappa"] * np.sqrt(v), [R(c)["robust_sd"] for c in nov])
    lo, hi = stats.t.ppf([0.025, 0.975], CFG["posterior_df"])[:, None] * sc_ + mu
    return pd.DataFrame({"T_K": q.T_K, "eta_mPa_s": np.exp(mu), "eta_95lo": np.exp(lo), "eta_95hi": np.exp(hi), "novelty": nov, "training_records_of_mixture": n,
                         "flag": np.where(seen, "", np.where(nov == "new_component", "OUT OF DOMAIN: unseen component", "unseen mixture: larger errors expected"))})


if __name__ == "__main__":
    hba, hbd, x, typ = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; temps = [float(t) for t in sys.argv[5:]]
    print(predict(hba, hbd, x, typ, temps).round(4).to_string(index=False))
