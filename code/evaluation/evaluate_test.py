"""ONE-TIME test evaluation (the only script that scores test labels).  Run after every model and the
configuration in code/configs/final.json are frozen (checksums in Results/test/FROZEN.sha256).

Final model (chosen on V_rec, code/experiments/final_vrec.py): "CR-TS-MLP-B"
  * mixture present in the training partition -> CR-TS-MLP ensemble coefficients (A, B, C) updated by the
    Bayesian mixture step, memory = all training-partition records of that mixture (fit + V_rec);
  * mixture absent from the training partition -> TS-MLP or CR-TS-MLP ensemble (selected per novelty class)
    + AARD-optimal shift of that class; both chosen by mixture-held-out CV inside the training partition
    (code/configs/ood_route.json, written by code/experiments/ood_route.py).
Sensitivity (pre-declared, secondary): memory = fitting subset only.
Compared on identical records: TS-MLP alone, CR-TS-MLP, Plain MLP, EDL, heteroscedastic ensemble, XGBoost,
Random Forest, CatBoost, per-mixture temperature correlation (memory = training partition), GC (Yu et al.).
Test sets: complete (743) and retained (737 = complete minus the 6 test records the upstream screen removed).
Writes Results/test/*.csv|json."""
import sys, os, json, numpy as np, pandas as pd, torch, joblib, warnings
from pathlib import Path

from report_comparisons import report
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, adapt as AD, probabilistic as PR, pipeline as P
OUT = f"{D.ROOT}/Results/test"; os.makedirs(OUT, exist_ok=True)
CFG = json.load(open(f"{HERE}/../configs/final.json"))
rec = D.load_records(); fit, val, test = D.split_dev(rec); tr = np.sort(np.r_[fit, val])
eta = rec.eta_exp.values; y = rec.ln_eta.values
PPj, SETS = P.load_sets(rec, f"{D.ROOT}/Model/preprocessors.json"); INDEX = json.load(open(f"{D.ROOT}/Model/model_index.json"))
assert PPj["fit_rids"] == rec.rid.values[fit].tolist() and PPj["val_rids"] == rec.rid.values[val].tolist()


def xs(name):
    X, sc, ctx, pre = SETS[INDEX[name]["pp"]]; return X, sc, ctx


def load_ens(name):
    X, sc, ctx = xs(name); b = torch.load(f"{D.ROOT}/Model/{name}.pt", weights_only=False); ms = []
    for st in b["states"]:
        m = D.build(b["hp"], ctx); m.load_state_dict(st); m.eval(); ms.append(m)
    return ms, X, sc, ctx


L, U = {}, {}            # ln predictions, uncertainty distributions
ts, X, sc, ctx = load_ens("TS-MLP"); L["TS-MLP"], Pts = D.predict_ln(ts, X, sc); Xts = X
cr, Xc, scc, _ = load_ens("CR-TS-MLP"); L["CR-TS-MLP"], _ = D.predict_ln(cr, Xc, scc)
pm, Xp, scp, _ = load_ens("Plain-MLP"); L["Plain-MLP"], _ = D.predict_ln(pm, Xp, scp)
(edl,), Xe, sce, _ = load_ens("EDL")
with torch.no_grad(): g, nu, a, b = (t.numpy().astype(float) for t in edl.nig(torch.tensor(Xe)))
L["EDL"] = g * sce.sy + sce.my
U["EDL"] = ("t", L["EDL"], np.sqrt(b * (1 + nu) / (nu * a)) * sce.sy, 2 * a)
epis = b / (nu * (a - 1)) * sce.sy ** 2; alea = b / (a - 1) * sce.sy ** 2
het, Xh, sch, _ = load_ens("Hetero-ensemble"); mus, vs = [], []
with torch.no_grad():
    for m in het:
        mu, var = m.dist(torch.tensor(Xh)); mus.append(mu.numpy() * sch.sy + sch.my); vs.append(var.numpy() * sch.sy ** 2)
mus, vs = np.array(mus), np.array(vs); L["Hetero-ensemble"] = mus.mean(0)
U["Hetero-ensemble"] = ("normal", mus.mean(0), np.sqrt(vs.mean(0) + mus.var(0)))
U["TS-MLP deep ensemble (spread)"] = ("normal", L["TS-MLP"], Pts.std(0) + 1e-6)
L["TS+CR"] = 0.5 * (L["TS-MLP"] + L["CR-TS-MLP"])
import xgboost as xgb
xm = xgb.XGBRegressor(); xm.load_model(f"{D.ROOT}/Model/XGBoost.json"); L["XGBoost"] = xm.predict(xs("XGBoost")[0])
L["RandomForest"] = joblib.load(f"{D.ROOT}/Model/RandomForest.joblib").predict(xs("RandomForest")[0])
from catboost import CatBoostRegressor
cm = CatBoostRegressor(); cm.load_model(f"{D.ROOT}/Model/CatBoost.cbm"); L["CatBoost"] = cm.predict(xs("CatBoost")[0])

# ---- final model
u = 1000.0 / rec.T_K.values - 1000.0 / ctx.T_ref; mix = rec.mixture.values
TH = {"TS": AD.ts_coefficients(ts, Xts), "CR": AD.ts_coefficients(cr, Xc)}; TH["TS+CR"] = 0.5 * (TH["TS"] + TH["CR"])
th0 = TH[CFG["final"]["prior"]]          # prior coefficients of the final model (chosen on V_rec, final_vrec.py)


def ts_b(memory, rows):
    p, v, n = AD.bayes_predict(th0[rows], u[rows], mix[rows], u[memory], y[memory], mix[memory], CFG["bayes"]); return p, v, n


nov = np.empty(len(rec), object); nov[fit] = "seen_mixture"; nov[val] = D.novelty(rec, fit, val); nov[test] = D.novelty(rec, tr, test)
ROUTE = json.load(open(f"{HERE}/../configs/ood_route.json"))      # from mixture-held-out CV in the training partition


def unseen(rows, classes):
    """Prediction for records whose mixture is not in memory: selected model + AARD-optimal shift of its class."""
    out = np.empty(len(rows))
    for j, (i, c) in enumerate(zip(rows, classes)):
        r = ROUTE.get(c, dict(model="CR-TS-MLP", shift=0.0)); out[j] = L[r["model"]][i] + r["shift"]
    return out


final = np.full(len(rec), np.nan); fvar = np.full(len(rec), np.nan); nmem = np.zeros(len(rec), int)
for rows, memory in ((fit, fit), (val, fit), (test, tr)):
    p, v, n = ts_b(memory, rows); seen = nov[rows] == "seen_mixture"
    final[rows] = np.where(seen, p, unseen(rows, nov[rows])); nmem[rows] = n
    # predictive scale: calibrated posterior (seen mixtures); out-of-fold robust sd of the class (unseen)
    fvar[rows] = np.where(seen, CFG["posterior_kappa"] ** 2 * v, [ROUTE.get(c, {}).get("robust_sd", 0.4) ** 2 for c in nov[rows]])
L["CR-TS-MLP-B (final)"] = final
U["CR-TS-MLP-B (final)"] = ("t", final, np.sqrt(fvar), np.full(len(rec), CFG["posterior_df"])) if CFG.get("posterior_df") else ("normal", final, np.sqrt(fvar))
p_fitmem, _, _ = ts_b(fit, test); sens = final.copy(); nov_fit = D.novelty(rec, fit, test)
sens[test] = np.where(nov_fit == "seen_mixture", p_fitmem, unseen(test, nov_fit))
L["CR-TS-MLP-B, memory = fit only (sensitivity)"] = sens


def tempfit(memory, rows):
    out = np.full(len(rows), np.nan); grp = pd.Series(memory).groupby(mix[memory]).apply(list).to_dict(); T = rec.T_K.values
    for j, i in enumerate(rows):
        idx = grp.get(mix[i])
        if not idx: continue
        uu = 1000.0 / T[idx]; k = len(np.unique(uu))
        out[j] = np.polyval(np.polyfit(uu, y[idx], 2 if k >= 4 else 1), 1000.0 / T[i]) if k >= 2 else y[idx].mean()
    return out


tf = np.full(len(rec), np.nan); tf[val] = tempfit(fit, val); tf[test] = tempfit(tr, test); tf[fit] = tempfit(fit, fit)
L["Temperature correlation (per mixture)"] = tf
L["GC (Yu et al. 2022)"] = np.log(rec.eta_GC.values)

# ---- per-record table
excl = rec.eta_exp.values >= 6400.0          # the 20 records removed by the upstream screen (6 in test)
per = rec[["rid", "S1_No", "Type", "HBA", "HBD", "x_HBA", "T_K", "Ref", "Set", "mixture", "pair", "eta_exp", "eta_GC"]].copy()
per["subset"] = np.where(np.isin(np.arange(len(rec)), fit), "fit", np.where(np.isin(np.arange(len(rec)), val), "V_rec", "test"))
per["upstream_screen_excluded"] = excl; per["novelty"] = nov; per["memory_records"] = nmem
for k, v in L.items(): per[f"eta[{k}]"] = np.exp(v); per[f"RD%[{k}]"] = 100 * (np.exp(v) - eta) / eta
per["TS_member_sd_ln"] = Pts.std(0); per["final_pred_scale_ln"] = np.sqrt(fvar); per["EDL_epistemic_var"] = epis; per["EDL_aleatoric_var"] = alea
per["EDL_t_scale"] = U["EDL"][2]; per["EDL_t_df"] = U["EDL"][3]; per["Hetero_sd_ln"] = U["Hetero-ensemble"][2]
per.to_csv(f"{OUT}/per_record_predictions.csv", index=False)

MODELS = list(L)
sets = {"fit": fit, "V_rec": val, "test_complete_743": test, "test_retained_737": test[~excl[test]]}
rows = []
for sname, idx in sets.items():
    for mname in MODELS:
        ok = idx[~np.isnan(L[mname][idx])]
        if not len(ok): continue
        d = D.metrics(eta[ok], np.exp(L[mname][ok])); d.update(set=sname, model=mname, coverage=len(ok) / len(idx), J=D.criterion(eta[ok], np.exp(L[mname][ok]))); rows.append(d)
M = pd.DataFrame(rows); M.to_csv(f"{OUT}/metrics_all_models.csv", index=False)

te = per[per.Set == "test"].copy(); A = lambda col, m: te.loc[m, col].abs().mean()
def breakdown(key, cats):
    out = []
    for c in cats:
        m = key == c
        if m.sum(): out.append(dict(group=c, N=int(m.sum()), **{mm: A(f"RD%[{mm}]", m) for mm in MODELS}))
    return pd.DataFrame(out)
breakdown(te.novelty, D.NOVELTY + []).to_csv(f"{OUT}/test_by_novelty.csv", index=False)
te["range"] = pd.cut(te.eta_exp, [0, 10, 100, 1000, np.inf], labels=["<=10", "10-100", "100-1000", ">1000"]).astype(str)
breakdown(te.range, ["<=10", "10-100", "100-1000", ">1000"]).to_csv(f"{OUT}/test_by_viscosity_range.csv", index=False)
breakdown(te.Type, ["I", "II", "III", "IV", "V"]).to_csv(f"{OUT}/test_by_DES_type.csv", index=False)
rb = [0, 5, 10, 20, 30, 50, np.inf]; rl = ["<5", "5-10", "10-20", "20-30", "30-50", ">50"]
pd.DataFrame({mm: pd.cut(te[f"RD%[{mm}]"].abs(), rb, labels=rl, right=False).value_counts(normalize=True).sort_index() * 100 for mm in MODELS if te[f"RD%[{mm}]"].notna().all()}).to_csv(f"{OUT}/test_ARD_distribution.csv")

# ---- probabilistic evaluation (test complete), overall and stratified
prob = []
for uname, dist in U.items():
    for sname in ("V_rec", "test_complete_743"):
        idx = sets[sname]; dd = tuple([dist[0]] + [np.asarray(v)[idx] for v in dist[1:]])
        s = PR.summary(dd, y[idx], np.exp(dd[1]), eta[idx]); s.update(model=uname, set=sname, stratum="all", N=len(idx)); prob.append(s)
    idx = sets["test_complete_743"]
    for key, vals in (("range", te.range.values), ("Type", te.Type.values), ("novelty", te.novelty.values)):
        for c in pd.unique(vals):
            m = vals == c
            if m.sum() < 5: continue
            ii = idx[m]; dd = tuple([dist[0]] + [np.asarray(v)[ii] for v in dist[1:]])
            s = PR.summary(dd, y[ii]); s.update(model=uname, set="test_complete_743", stratum=f"{key}={c}", N=int(m.sum())); prob.append(s)
pd.DataFrame(prob).to_csv(f"{OUT}/uncertainty_metrics.csv", index=False)
for uname, dist in U.items():
    idx = sets["test_complete_743"]; dd = tuple([dist[0]] + [np.asarray(v)[idx] for v in dist[1:]]); lv, emp = PR.calibration_curve(dd, y[idx])
    pd.DataFrame({"nominal": lv, "empirical": emp}).to_csv(f"{OUT}/calibration_curve_{uname.split(' ')[0]}.csv", index=False)

summary = dict(n_test=len(test), n_test_retained=int((~excl[test]).sum()),
               test_novelty_counts=pd.Series(nov[test]).value_counts().to_dict(),
               GC_published_check={s: D.aard(eta[rec.Set == s], rec.eta_GC.values[rec.Set == s]) for s in ("training", "test")},
               EDL_median_epistemic_test=float(np.median(epis[test])), EDL_median_aleatoric_test=float(np.median(alea[test])))
summary.update(report(per, Path(OUT)))
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
pd.set_option("display.width", 250)
print(M[M.set.str.startswith("test")][["set", "model", "N", "coverage", "AARD", "MedARD", "CVaR1", "MaxARD", "R2_ln", "within10", "over20", "over30"]].round(3).to_string(index=False))
print(json.dumps(summary, indent=1))
