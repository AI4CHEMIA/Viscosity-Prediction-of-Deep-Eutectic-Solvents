"""Sanity checks of the released pipeline (run last; writes Results/sanity/sanity_report.json|md).

 1  data integrity         2,229 records; 1,486 training / 743 test; unique ids; Table S1 GC values
                           reproduce the published GC AARD of Yu et al.
 2  partition              fit, V_rec and test are disjoint; stored fit/V_rec ids equal the recomputed split
 3  test-label isolation   (a) a fresh preprocessor fitted on a copy of the records whose TEST labels are
                           replaced by random numbers selects exactly the stored inputs with identical
                           medians; (b) all frozen models, and the final CR-TS-MLP-B (whose memory is the
                           training partition), give identical test predictions on that copy
 4  frozen artefacts       SHA-256 of every file in Model/ and code/configs/ equals Results/test/FROZEN.sha256
 5  reproducibility        test predictions recomputed from the stored models equal per_record_predictions.csv
 6  metric recomputation   AARD, MaxARD, R2, RMSE and MAE recomputed independently from the per-record table;
                           identities ARD = 100|exp(r) - 1| (r = ln-residual) and RMSE^2/(1 - R2) = Var(ln eta)
 7  figures                every number printed in a figure (Results/figures_numbers.json) equals the tables
 8  overlap                component / pair / composition overlap of the test partition with training"""
import sys, os, json, hashlib, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P, adapt as AD
from features import Preprocessor, candidate_matrix
OUT = f"{D.ROOT}/Results/sanity"; os.makedirs(OUT, exist_ok=True)
rep, ok_all = {}, True


def check(name, cond, **info):
    global ok_all
    rep[name] = dict(passed=bool(cond), **{k: (v if isinstance(v, (int, float, str, bool, list, dict, type(None))) else str(v)) for k, v in info.items()})
    ok_all &= bool(cond); print(("PASS " if cond else "FAIL ") + name, {k: v for k, v in info.items()} if info else "", flush=True)


rec = D.load_records(); fit, val, test = D.split_dev(rec); tr = np.sort(np.r_[fit, val]); eta = rec.eta_exp.values
CFG = json.load(open(f"{HERE}/../configs/final.json")); ROUTE = json.load(open(f"{HERE}/../configs/ood_route.json"))
# 1
gc_tr = D.aard(eta[rec.Set == "training"], rec.eta_GC.values[rec.Set == "training"]); gc_te = D.aard(eta[rec.Set == "test"], rec.eta_GC.values[rec.Set == "test"])
check("1 data integrity", len(rec) == 2229 and (rec.Set == "training").sum() == 1486 and (rec.Set == "test").sum() == 743 and rec.rid.is_unique,
      n=len(rec), GC_AARD_training=round(gc_tr, 3), GC_AARD_test=round(gc_te, 3), note="Yu et al. report 8.12 % (training) and 8.64 % (test)")
check("1b GC reproduces publication", abs(gc_tr - 8.12) < 0.05 and abs(gc_te - 8.64) < 0.05)
# 2
PPj = json.load(open(f"{D.ROOT}/Model/preprocessors.json"))
check("2 partition disjoint and stored", not (set(fit) & set(val) or set(fit) & set(test) or set(val) & set(test)) and len(fit) + len(val) == 1486
      and PPj["fit_rids"] == rec.rid.values[fit].tolist() and PPj["val_rids"] == rec.rid.values[val].tolist(), n_fit=len(fit), n_val=len(val), n_test=len(test))
# 3a
rec2 = rec.copy(); rng = np.random.default_rng(123); fake = np.exp(rng.uniform(0, 9, len(test)))
rec2.loc[test, "eta_exp"] = fake; rec2.loc[test, "ln_eta"] = np.log(fake); rec2.loc[test, "eta_GC"] = np.nan
C2 = candidate_matrix(rec2, D.ROOT)
same = []
for tag, d in PPj["sets"].items():
    stored = Preprocessor.from_dict(d["preprocessor"]); cfg = {**dict(k_hba=20, k_hbd=40, k_gc=0, k_hba3d=0, k_hbd3d=0), **d["cfg"]}
    fresh = Preprocessor(**cfg).fit(C2.iloc[fit], rec2.ln_eta.values[fit])
    same.append(list(fresh.columns) == list(stored.columns) and np.allclose(fresh.medians[fresh.columns].values, stored.medians[stored.columns].values, equal_nan=True))
check("3a preprocessing independent of test labels", all(same), sets=list(PPj["sets"]))
# 3b + 5
per = pd.read_csv(f"{D.ROOT}/Results/test/per_record_predictions.csv"); assert (per.rid.values == rec.rid.values).all()
INDEX = json.load(open(f"{D.ROOT}/Model/model_index.json"))


def predictions(R):
    _, SETS = P.load_sets(R, f"{D.ROOT}/Model/preprocessors.json"); out = {}
    for name in ("TS-MLP", "CR-TS-MLP", "Plain-MLP"):
        X, sc, ctx, pre = SETS[INDEX[name]["pp"]]; b = torch.load(f"{D.ROOT}/Model/{name}.pt", weights_only=False); ms = []
        for st in b["states"]:
            m = D.build(b["hp"], ctx); m.load_state_dict(st); m.eval(); ms.append(m)
        out[name] = D.predict_ln(ms, X, sc)[0]
        if name == "TS-MLP": ts, Xt, ctx_t = ms, X, ctx
        if name == "CR-TS-MLP": cr, Xc = ms, X
    import xgboost as xgb
    xm = xgb.XGBRegressor(); xm.load_model(f"{D.ROOT}/Model/XGBoost.json"); out["XGBoost"] = xm.predict(SETS[INDEX["XGBoost"]["pp"]][0])
    u = 1000.0 / R.T_K.values - 1000.0 / ctx_t.T_ref; TH = {"TS": AD.ts_coefficients(ts, Xt), "CR": AD.ts_coefficients(cr, Xc)}; TH["TS+CR"] = 0.5 * (TH["TS"] + TH["CR"])
    th0 = TH[CFG["final"]["prior"]]; out["TS+CR"] = 0.5 * (out["TS-MLP"] + out["CR-TS-MLP"]); mix = R.mixture.values; yy = R.ln_eta.values
    p, _, _ = AD.bayes_predict(th0[test], u[test], mix[test], u[tr], yy[tr], mix[tr], CFG["bayes"]); nov = D.novelty(R, tr, test)
    out["CR-TS-MLP-B (final)"] = np.where(nov == "seen_mixture", p, [out[ROUTE.get(c, {"model": "CR-TS-MLP"})["model"]][i] + ROUTE.get(c, {"shift": 0})["shift"] for i, c in zip(test, nov)])
    out["CR-TS-MLP-B (final)"] = np.r_[out["CR-TS-MLP-B (final)"]]; out.pop("TS+CR")
    return out


P.CACHE_OFF = True; P._CAND.clear(); A1 = predictions(rec); P._CAND.clear(); A2 = predictions(rec2); P._CAND.clear()
diff_shuffle = {k: float(np.max(np.abs((A1[k][test] if len(A1[k]) == len(rec) else A1[k]) - (A2[k][test] if len(A2[k]) == len(rec) else A2[k])))) for k in A1}
check("3b test predictions independent of test labels", max(diff_shuffle.values()) < 1e-9, max_abs_diff_ln=diff_shuffle)
diff_rep = {k: float(np.max(np.abs(np.exp(A1[k][test] if len(A1[k]) == len(rec) else A1[k]) - per[f"eta[{k}]"].values[test]) / eta[test] * 100)) for k in A1}
check("5 reproducibility of stored test predictions (max |diff| in % of eta)", max(diff_rep.values()) < 1e-3, max_rel_diff_pct=diff_rep)
# 4
fro = f"{D.ROOT}/Results/test/FROZEN.sha256"; bad = []
for line in open(fro):
    h, f = line.split(maxsplit=1); f = f.strip()
    if hashlib.sha256(open(f"{D.ROOT}/{f}", "rb").read()).hexdigest() != h: bad.append(f)
check("4 frozen artefacts unchanged since the test evaluation", not bad, files=sum(1 for _ in open(fro)), changed=bad)
# 6
M = pd.read_csv(f"{D.ROOT}/Results/test/metrics_all_models.csv"); worst = 0.0; ident = 0.0; rid_ = []
sets = {"test_complete_743": per.Set.eq("test"), "test_retained_737": per.Set.eq("test") & ~per.upstream_screen_excluded}
for sname, msk in sets.items():
    for mname in M[M.set == sname].model:
        e, p = per.loc[msk, "eta_exp"].values, per.loc[msk, f"eta[{mname}]"].values; okk = ~np.isnan(p); e, p = e[okk], p[okk]
        a = 100 * np.abs(p - e) / e; r = np.log(p) - np.log(e); ident = max(ident, np.max(np.abs(a - 100 * np.abs(np.expm1(r)))))
        row = M[(M.set == sname) & (M.model == mname)].iloc[0]
        rmse = np.sqrt(np.mean(r ** 2)); r2 = 1 - np.sum(r ** 2) / np.sum((np.log(e) - np.log(e).mean()) ** 2)
        worst = max(worst, abs(a.mean() - row.AARD), abs(a.max() - row.MaxARD), abs(r2 - row.R2_ln), abs(rmse - row.RMSE_ln), abs(np.abs(r).mean() - row.MAE_ln))
        rid_.append(abs(rmse ** 2 / (1 - r2) - np.var(np.log(e))))
check("6 metrics recomputed from per-record predictions (tolerance 1e-4 percentage points; float32 network outputs)", worst < 1e-4 and ident < 1e-6 and max(rid_) < 1e-9, max_abs_metric_diff=worst,
      max_identity_error_ARD=ident, max_identity_error_RMSE2_over_1mR2=max(rid_))
# 7
fn = f"{D.ROOT}/Results/figures_numbers.json"
if os.path.exists(fn):
    F = json.load(open(fn)); bad = {k: v for k, v in F.items() if abs(v["figure"] - v["table"]) > 0.005}
    check("7 numbers shown in figures equal the tables", not bad, n_numbers=len(F), mismatches=bad)
# 8
nov = D.novelty(rec, tr, test); comp = lambda idx: set(rec.HBA.values[idx]) | set(rec.HBD.values[idx])
ov = dict(test_records=len(test), mixture_seen=int((nov == "seen_mixture").sum()), pair_seen_new_composition=int((nov == "new_comp").sum()),
          components_seen_new_pair=int((nov == "known_parts").sum()), new_component=int((nov == "new_component").sum()),
          pair_seen_any=int(np.isin(rec.pair.values[test], rec.pair.values[tr]).sum()), components_in_test=len(comp(test)), components_in_test_not_in_training=len(comp(test) - comp(tr)))
check("8 overlap of the test partition with training (reported, not a pass criterion)", True, **ov)
rep["all_passed"] = bool(ok_all)
json.dump(rep, open(f"{OUT}/sanity_report.json", "w"), indent=1)
with open(f"{OUT}/sanity_report.md", "w") as f:
    f.write("# Sanity report\n\n| check | result | details |\n|---|---|---|\n")
    for k, v in rep.items():
        if k == "all_passed": continue
        f.write(f"| {k} | {'PASS' if v['passed'] else 'FAIL'} | {json.dumps({a: b for a, b in v.items() if a != 'passed'})[:400].replace('|', '/')} |\n")
    f.write(f"\n**All checks passed: {ok_all}**\n")
print("ALL PASSED" if ok_all else "SOME CHECKS FAILED")
