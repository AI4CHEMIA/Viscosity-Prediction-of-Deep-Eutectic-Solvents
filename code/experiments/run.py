"""Development runner (training partition only; test records are never used).

Usage: python run.py <mode> <name> '<json hp>' [seeds]
  mode = vrec            : fit on the fitting subset, score on V_rec
  mode = gcv:<grouping>  : 5-fold grouped CV over the training partition, grouping in
                           {mixture, pair, HBA, HBD, Ref}; preprocessor refitted inside each fold
hp: {"model": ts|cr|plain|edl|hetero|xgb|rf|cat|tempfit, "pp": {k_hba, k_hbd, k_gc, k_hba3d, k_hbd3d}, ...}
Appends to Results/validation/dev_log.csv (vrec) or Results/grouped_cv/gcv_log.csv (gcv);
writes predictions to Results/<...>/pred_<mode>_<name>.csv."""
import sys, os, json, time, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
mode, name, hp = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
seeds = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0]
rec = D.load_records(); fit, val, test = D.split_dev(rec); TEST = set(test.tolist())
eta = rec.eta_exp.values; y = rec.ln_eta.values


def tempfit(tr, ev, kind):
    """Per-mixture temperature correlation fitted on training records of the same mixture."""
    out = np.full(len(ev), np.nan); T = rec.T_K.values; mix = rec.mixture.values
    groups = pd.Series(tr).groupby(mix[tr]).apply(list).to_dict()
    for j, i in enumerate(ev):
        idx = groups.get(mix[i])
        if not idx: continue
        u = 1000.0 / T[idx]; yy = y[idx]; ut = 1000.0 / T[i]
        if len(np.unique(u)) >= 4 and kind == "quad":
            c = np.polyfit(u, yy, 2)
        elif len(np.unique(u)) >= 2:
            c = np.polyfit(u, yy, 1)
        else:
            out[j] = yy.mean(); continue
        out[j] = np.polyval(c, ut)
    return np.exp(out)


def fit_predict(tr, ev, seed, use_val):
    assert not (set(tr.tolist()) | set(ev.tolist())) & TEST, "test record used in development"
    kind = hp["model"]
    if kind == "tempfit": return tempfit(tr, ev, hp.get("form", "lin")), None
    X, sc, ctx, pre = P.prepare(rec, tr, hp.get("pp", {}))
    if kind in ("xgb", "rf", "cat"):
        Xr = X  # standardised inputs are fine for trees
        p = {k: v for k, v in hp.items() if k not in ("model", "pp")}
        if kind == "xgb":
            import xgboost as xgb; m = xgb.XGBRegressor(**p, n_jobs=1, random_state=seed, tree_method="hist")
        elif kind == "rf":
            from sklearn.ensemble import RandomForestRegressor; m = RandomForestRegressor(**p, n_jobs=1, random_state=seed)
        else:
            from catboost import CatBoostRegressor; m = CatBoostRegressor(**p, random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False)
        m.fit(Xr[tr], y[tr]); return np.exp(m.predict(Xr[ev])), None
    if use_val:
        m, best, ep = D.train_one(X[tr], y[tr], sc, ctx, hp, seed, Xv=X[ev], yv_eta=eta[ev])
    else:
        m, best, ep = D.train_one(X[tr], y[tr], sc, ctx, hp, seed)
    if kind == "edl":                       # also return the epistemic component (ln units^2)
        with torch.no_grad(): g, nu, a, b = (t.numpy().astype(float) for t in m.nig(torch.tensor(X[ev])))
        EXTRA["epistemic_var"][ev] = b / (nu * (a - 1)) * sc.sy ** 2; EXTRA["aleatoric_var"][ev] = b / (a - 1) * sc.sy ** 2
    return np.exp(D.predict_ln([m], X[ev], sc)[0]), ep


rows, t0 = [], time.time()
EXTRA = {"epistemic_var": np.full(len(rec), np.nan), "aleatoric_var": np.full(len(rec), np.nan)}
if mode == "vrec":
    out_dir = f"{D.ROOT}/Results/validation"; log = f"{out_dir}/dev_log.csv"; L = []
    for s in seeds:
        p, ep = fit_predict(fit, val, s, True); L.append(np.log(p))
        d = D.metrics(eta[val], p); d.update(name=name, seed=s, best_epoch=ep, J=D.criterion(eta[val], p)); rows.append(d)
    if len(seeds) > 1:
        p = np.exp(np.mean(L, 0)); d = D.metrics(eta[val], p); d.update(name=name, seed="ens", J=D.criterion(eta[val], p)); rows.append(d)
    pd.DataFrame({"rid": val, "eta_exp": eta[val], "eta_pred": p}).to_csv(f"{out_dir}/pred_vrec_{name}.csv", index=False)
elif mode.startswith("gcv:"):
    by = mode.split(":")[1]; out_dir = f"{D.ROOT}/Results/grouped_cv"; log = f"{out_dir}/gcv_log.csv"
    folds = D.group_folds(rec, by); oof = np.full(len(rec), np.nan); nov = np.empty(len(rec), object)
    for s in seeds:
        o = np.full(len(rec), np.nan)
        for tr, ho in folds:
            o[ho] = fit_predict(tr, ho, s, False)[0]; nov[ho] = D.novelty(rec, tr, ho)
        oof = o if s == seeds[0] else np.exp((np.log(oof) * seeds.index(s) + np.log(o)) / (seeds.index(s) + 1))
    ho_all = np.concatenate([h for _, h in folds]); ok = ho_all[~np.isnan(oof[ho_all])]
    d = D.metrics(eta[ok], oof[ok]); d.update(name=name, grouping=by, seeds=len(seeds), coverage=len(ok) / len(ho_all), J=D.criterion(eta[ok], oof[ok])); rows.append(d)
    for c in D.NOVELTY:
        mm = ok[nov[ok] == c]
        if len(mm): rows.append(dict(name=name, grouping=by, novelty=c, N=len(mm), AARD=D.aard(eta[mm], oof[mm]), MedARD=float(np.median(D.ard(eta[mm], oof[mm])))))
    po = pd.DataFrame({"rid": ho_all, "eta_exp": eta[ho_all], "eta_pred": oof[ho_all], "novelty": nov[ho_all]})
    if hp["model"] == "edl": po["epistemic_var"] = EXTRA["epistemic_var"][ho_all]; po["aleatoric_var"] = EXTRA["aleatoric_var"][ho_all]
    po.to_csv(f"{out_dir}/pred_{by}_{name}.csv", index=False)
else:
    raise SystemExit("mode must be vrec or gcv:<grouping>")
R = pd.DataFrame(rows); R["hp"] = json.dumps(hp); R["secs"] = round(time.time() - t0)
R.to_csv(log, mode="a", header=not os.path.exists(log), index=False)
cols = [c for c in ["name", "grouping", "novelty", "seed", "N", "AARD", "MedARD", "CVaR1", "MaxARD", "J", "over20", "coverage"] if c in R]
print(R[cols].round(3).to_string(index=False), f"| {time.time()-t0:.0f}s", flush=True)
