"""Train every final model from the frozen configuration code/configs/final.json.
All models are fitted on the fitting subset (1,208 records); network checkpoints are selected on
V_rec (278 records).  Test records are never read here (asserted in pipeline.prepare).
Each model may carry its own descriptor-selection setting ("pp"; tuned on V_rec); the fitted
preprocessors and scalers are stored in Model/preprocessors.json and every model records its tag in
Model/model_index.json.
Usage: python train_all.py [model names ...]   (default: all)"""
import sys, os, json, time, numpy as np, pandas as pd, torch, joblib, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "lib"))
import desvisc as D, pipeline as P
torch.set_num_threads(int(os.environ.get("THREADS", "1")))
CFG = json.load(open(f"{HERE}/configs/final.json"))
rec = D.load_records(); fit, val, test = D.split_dev(rec); eta = rec.eta_exp.values; y = rec.ln_eta.values
assert not np.isin(fit, test).any() and not np.isin(val, test).any()
MD = f"{D.ROOT}/Model"; os.makedirs(MD, exist_ok=True)
KEYS = {"TS-MLP": ("ts", 10), "CR-TS-MLP": ("cr", 10), "Plain-MLP": ("plain", 10), "EDL": ("edl", 1),
        "Hetero-ensemble": ("hetero", 5), "XGBoost": ("xgb", 0), "RandomForest": ("rf", 0), "CatBoost": ("cat", 0)}
want = sys.argv[1:] or list(KEYS)
ppf, idxf = f"{MD}/preprocessors.json", f"{MD}/model_index.json"
PPS = json.load(open(ppf)) if os.path.exists(ppf) else dict(fit_rids=rec.rid.values[fit].tolist(), val_rids=rec.rid.values[val].tolist(), sets={})


def data(hp):
    cfg = hp.get("pp", CFG["pp"]); tag = P.pp_tag(cfg)
    X, sc, ctx, pre = P.prepare(rec, fit, cfg)
    PPS["sets"][tag] = dict(cfg=cfg, preprocessor=pre.to_dict(), scaler=sc.to_dict())
    return X, sc, ctx, pre, tag, {k: v for k, v in hp.items() if k != "pp"}


def ensemble(name, hp, n):
    X, sc, ctx, pre, tag, hp = data(hp); members, log = [], []
    for s in range(n):
        t = time.time(); lc = [] if s == 0 else None
        m, v, ep = D.train_one(X[fit], y[fit], sc, ctx, hp, 100 + s, Xv=X[val], yv_eta=eta[val], log=lc); members.append(m)
        if lc: pd.DataFrame(lc).to_csv(f"{D.ROOT}/Results/validation/learning_curve_{name}_member0.csv", index=False)
        ens = np.exp(D.predict_ln(members, X[val], sc)[0])
        log.append(dict(member=s, seed=100 + s, member_val_J=v, best_epoch=ep, ensemble_val_AARD=D.aard(eta[val], ens), ensemble_val_J=D.criterion(eta[val], ens), secs=round(time.time() - t)))
        print(name, log[-1], flush=True)
    torch.save(dict(name=name, hp=hp, pp=tag, columns=pre.columns, states=[m.state_dict() for m in members], member_log=log), f"{MD}/{name}.pt")
    pd.DataFrame(log).to_csv(f"{D.ROOT}/Results/validation/members_{name}.csv", index=False)
    return dict(file=f"{name}.pt", pp=tag, hp=hp, n_members=n, V_rec_AARD=log[-1]["ensemble_val_AARD"], V_rec_J=log[-1]["ensemble_val_J"])


def tree(name, kind, hp):
    X, sc, ctx, pre, tag, hp = data(hp); p = {k: v for k, v in hp.items() if k != "model"}
    if kind == "xgb":
        import xgboost as xgb; m = xgb.XGBRegressor(**p, n_jobs=2, random_state=0, tree_method="hist").fit(X[fit], y[fit]); f = "XGBoost.json"; m.save_model(f"{MD}/{f}")
    elif kind == "rf":
        from sklearn.ensemble import RandomForestRegressor; m = RandomForestRegressor(**p, n_jobs=2, random_state=0).fit(X[fit], y[fit]); f = "RandomForest.joblib"; joblib.dump(m, f"{MD}/{f}", compress=3)
    else:
        from catboost import CatBoostRegressor; m = CatBoostRegressor(**p, random_seed=0, verbose=0, thread_count=2, allow_writing_files=False).fit(X[fit], y[fit]); f = "CatBoost.cbm"; m.save_model(f"{MD}/{f}")
    pv = np.exp(m.predict(X[val])); print(name, "V_rec AARD %.3f J %.3f" % (D.aard(eta[val], pv), D.criterion(eta[val], pv)), flush=True)
    return dict(file=f, pp=tag, hp=hp, n_members=1, V_rec_AARD=D.aard(eta[val], pv), V_rec_J=D.criterion(eta[val], pv))


def save(name, entry):
    """Merge into the on-disk files (several train_all processes may run in parallel)."""
    pps = json.load(open(ppf)) if os.path.exists(ppf) else PPS; pps["sets"].update(PPS["sets"])
    idx = json.load(open(idxf)) if os.path.exists(idxf) else {}; idx[name] = entry
    json.dump(pps, open(ppf, "w")); json.dump(idx, open(idxf, "w"), indent=1)


for name in want:
    key, n = KEYS[name]; hp = CFG[key]
    save(name, ensemble(name, hp, n) if n else tree(name, key, hp))
