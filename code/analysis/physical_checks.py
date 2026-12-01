"""Physical plausibility of the predicted response surfaces (reviewer 1, point 20).

1. Temperature sweeps.  For every mixture in the dataset, ln eta is predicted on 61 temperatures
   spanning its reported range +/- 10 K (only the input temperatures are used, no labels).  Reported:
   positivity (automatic: eta = exp(.)), monotonic decrease of eta with T, interior extrema, and a
   roughness index (largest |second difference| of ln eta on the 1/T grid).
2. Composition sweeps.  For every HBA-HBD pair reported at >= 2 compositions, x_HBA is swept over its
   reported range at the pair's median temperature; the number of interior local extrema of ln eta(x)
   is counted (>= 2 extrema = oscillation).  x_HBD = 1 - x_HBA throughout.
3. Held-out systems.  Six representative pairs (Types II, III and V) are removed from the fitting
   subset; TS-MLP and CR-TS-MLP (final hyper-parameters, one seed) are refitted without them and
   their complete viscosity-temperature curves are compared with the held-out training-partition
   measurements (Fig. S5).  No test record is used for fitting or plotted.
Models: TS-MLP, CR-TS-MLP, final CR-TS-MLP-B (coefficients after the mixture update, memory = training
partition), plain MLP, XGBoost.  Writes Results/physical/*.csv."""
import sys, os, json, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P, adapt as AD
torch.set_num_threads(int(os.environ.get("THREADS", "2")))
OUT = f"{D.ROOT}/Results/physical"; os.makedirs(OUT, exist_ok=True)
CFG = json.load(open(f"{HERE}/../configs/final.json"))
rec = D.load_records(); fit, val, test = D.split_dev(rec); tr = np.sort(np.r_[fit, val]); y = rec.ln_eta.values; eta = rec.eta_exp.values
_, SETS = P.load_sets(rec, f"{D.ROOT}/Model/preprocessors.json"); INDEX = json.load(open(f"{D.ROOT}/Model/model_index.json"))


def ens(name):
    X, sc, ctx, pre = SETS[INDEX[name]["pp"]]; b = torch.load(f"{D.ROOT}/Model/{name}.pt", weights_only=False); ms = []
    for st in b["states"]:
        m = D.build(b["hp"], ctx); m.load_state_dict(st); m.eval(); ms.append(m)
    return ms, pre, sc, ctx


MODELS = {k: ens(k) for k in ("TS-MLP", "CR-TS-MLP", "Plain-MLP")}
import xgboost as xgb
xm = xgb.XGBRegressor(); xm.load_model(f"{D.ROOT}/Model/XGBoost.json")
_, _, _, pre_x = SETS[INDEX["XGBoost"]["pp"]]; sc_x = SETS[INDEX["XGBoost"]["pp"]][1]
C = P.candidates(rec)


def raw_rows(name_pre, i, n):
    return np.repeat(name_pre.transform(C.iloc[[i]]).values, n, 0)


def predict(model, i, T=None, x=None):
    """ln eta for record i's mixture with T and/or x_HBA replaced (arrays)."""
    n = len(T) if T is not None else len(x); out = {}
    for k, (ms, pre, sc, ctx) in MODELS.items():
        R = raw_rows(pre, i, n); cols = list(pre.columns)
        if T is not None: R[:, cols.index("T_K")] = T
        if x is not None: R[:, cols.index("x_HBA")] = x; R[:, cols.index("x_HBD")] = 1 - x
        out[k] = D.predict_ln(ms, sc.x(R), sc)[0]
    R = raw_rows(pre_x, i, n); cols = list(pre_x.columns)
    if T is not None: R[:, cols.index("T_K")] = T
    if x is not None: R[:, cols.index("x_HBA")] = x; R[:, cols.index("x_HBD")] = 1 - x
    out["XGBoost"] = xm.predict(sc_x.x(R))
    return out


# final model coefficients (seen mixtures: Bayesian update with the training-partition memory)
ts, pre_t, sc_t, ctx_t = MODELS["TS-MLP"]; Xt = SETS[INDEX["TS-MLP"]["pp"]][0]
u_all = 1000.0 / rec.T_K.values - 1000.0 / ctx_t.T_ref; mix = rec.mixture.values
mem = set(mix[tr]); B = CFG["bayes"]
cr_, _, _, _ = MODELS["CR-TS-MLP"]; Xc = SETS[INDEX["CR-TS-MLP"]["pp"]][0]
TH = {"TS": AD.ts_coefficients(ts, Xt), "CR": AD.ts_coefficients(cr_, Xc)}; TH["TS+CR"] = 0.5 * (TH["TS"] + TH["CR"]); th0 = TH[CFG["final"]["prior"]]
first = rec.reset_index().groupby("mixture")["index"].first()
rows_T = []
for mx_, i in first.items():
    Ti = rec.T_K.values[mix == mx_]; T = np.linspace(Ti.min() - 10, Ti.max() + 10, 61); u = 1000.0 / T - 1000.0 / ctx_t.T_ref
    P_ = predict(None, i, T=T)
    if mx_ in mem:
        p, v, n = AD.bayes_predict(np.repeat(th0[[i]], len(T), 0), u, np.array([mx_] * len(T)), u_all[tr], y[tr], mix[tr], B); P_["CR-TS-MLP-B (final)"] = p
    for k, lp in P_.items():
        d = np.diff(lp); d2 = np.abs(np.diff(lp, 2)).max()
        ext = int(((d[:-1] * d[1:]) < 0).sum())
        rows_T.append(dict(model=k, mixture=mx_, seen=mx_ in mem, T_min=T[0], T_max=T[-1], monotone_decreasing=bool((d < 0).all()),
                           interior_extrema=ext, flat_steps=int((np.abs(d) < 1e-9).sum()), roughness=float(d2)))
RT = pd.DataFrame(rows_T); RT.to_csv(f"{OUT}/temperature_sweeps.csv", index=False)
# representative test DESs (final model curves for Fig. S3): ChCl with five HBDs at x_HBA = 1/3
rep = []
for hbd in ("Ethylene glycol", "Urea", "Levulinic acid", "Phenol", "Glycerol"):
    cand = [m_ for m_ in first.index if m_.startswith(f"Choline chloride | {hbd} | x=0.33")]
    if not cand: continue
    mx_ = cand[0]; i = first[mx_]; Ti = rec.T_K.values[mix == mx_]; T = np.linspace(Ti.min() - 5, Ti.max() + 5, 81); u = 1000.0 / T - 1000.0 / ctx_t.T_ref
    p, v, n = AD.bayes_predict(np.repeat(th0[[i]], len(T), 0), u, np.array([mx_] * len(T)), u_all[tr], y[tr], mix[tr], B)
    rep += [dict(mixture=mx_, T_K=t_, eta_final=np.exp(pp_), sd_ln=np.sqrt(vv)) for t_, pp_, vv in zip(T, p, v)]
pd.DataFrame(rep).to_csv(f"{OUT}/representative_curves.csv", index=False)
sumT = RT.groupby("model").agg(mixtures=("mixture", "size"), monotone_pct=("monotone_decreasing", lambda s: 100 * s.mean()),
                               with_extremum_pct=("interior_extrema", lambda s: 100 * (s > 0).mean()),
                               with_flat_steps_pct=("flat_steps", lambda s: 100 * (s > 0).mean()), median_roughness=("roughness", "median")).reset_index()
sumT.to_csv(f"{OUT}/temperature_sweeps_summary.csv", index=False); print(sumT.round(3).to_string(index=False))

rows_x = []
for pr, g in rec.groupby("pair"):
    xs = np.unique(g.x_HBA.values)
    if len(xs) < 2: continue
    i = g.index[0]; x = np.linspace(xs.min(), xs.max(), 61); Tm = float(np.median(g.T_K))
    P_ = predict(None, i, T=np.full(len(x), Tm), x=x)
    for k, lp in P_.items():
        d = np.diff(lp); ext = int(((d[:-1] * d[1:]) < 0).sum())
        rows_x.append(dict(model=k, pair=pr, x_min=xs.min(), x_max=xs.max(), T=Tm, n_compositions=len(xs), interior_extrema=ext,
                           roughness=float(np.abs(np.diff(lp, 2)).max())))
RX = pd.DataFrame(rows_x); RX.to_csv(f"{OUT}/composition_sweeps.csv", index=False)
sumX = RX.groupby("model").agg(pairs=("pair", "size"), monotone_pct=("interior_extrema", lambda s: 100 * (s == 0).mean()),
                               one_extremum_pct=("interior_extrema", lambda s: 100 * (s == 1).mean()),
                               oscillating_pct=("interior_extrema", lambda s: 100 * (s >= 2).mean()), median_roughness=("roughness", "median")).reset_index()
sumX.to_csv(f"{OUT}/composition_sweeps_summary.csv", index=False); print(sumX.round(3).to_string(index=False))

# ---- held-out systems (pair-held-out refit inside the training partition)
HOLD = ["Choline chloride | Glycerol", "Choline chloride | Urea", "Tetrabutylammonium chloride | Ethylene glycol",
        "Thymol | Decanoic acid", "DL-menthol | Octanoic acid", "Chromic chloride hexahydrate | Choline chloride"]
keep = fit[~np.isin(rec.pair.values[fit], HOLD)]; ho = tr[np.isin(rec.pair.values[tr], HOLD)]
curves, pts = [], []
for name, key in (("TS-MLP", "ts"), ("CR-TS-MLP", "cr")):
    hp = {k: v for k, v in CFG[key].items() if k != "pp"}; X, sc, ctx, pre = P.prepare(rec, keep, CFG[key].get("pp", CFG["pp"]))
    f = f"{D.ROOT}/Results/logs/models_cache/heldout_pairs_{key}.pt"; m = D.build(hp, ctx)
    if os.path.exists(f): m.load_state_dict(torch.load(f)); m.eval()
    else: m, _, _ = D.train_one(X[keep], y[keep], sc, ctx, hp, 100); torch.save(m.state_dict(), f)
    pho = np.exp(D.predict_ln([m], X[ho], sc)[0])
    for i, p in zip(ho, pho): pts.append(dict(model=name, rid=rec.rid.values[i], pair=rec.pair.values[i], mixture=rec.mixture.values[i], x_HBA=rec.x_HBA.values[i],
                                              T_K=rec.T_K.values[i], eta_exp=eta[i], eta_pred=p, eta_GC=rec.eta_GC.values[i], ARD=100 * abs(p - eta[i]) / eta[i]))
    for mx_ in pd.unique(rec.mixture.values[ho]):
        idx = ho[rec.mixture.values[ho] == mx_]; i = idx[0]; T = np.linspace(rec.T_K.values[idx].min() - 10, rec.T_K.values[idx].max() + 10, 61)
        R = np.repeat(pre.transform(C.iloc[[i]]).values, len(T), 0); R[:, list(pre.columns).index("T_K")] = T
        for t_, lp in zip(T, D.predict_ln([m], sc.x(R), sc)[0]): curves.append(dict(model=name, pair=rec.pair.values[i], mixture=mx_, x_HBA=rec.x_HBA.values[i], T_K=t_, eta_pred=np.exp(lp)))
PT = pd.DataFrame(pts); PT.to_csv(f"{OUT}/heldout_pairs_points.csv", index=False); pd.DataFrame(curves).to_csv(f"{OUT}/heldout_pairs_curves.csv", index=False)
print(PT.groupby(["model", "pair"]).ARD.mean().unstack(0).round(2)); print(PT.groupby("model").ARD.mean().round(2), "GC", (100 * abs(PT.eta_GC - PT.eta_exp) / PT.eta_exp).groupby(PT.model).mean().round(2))
