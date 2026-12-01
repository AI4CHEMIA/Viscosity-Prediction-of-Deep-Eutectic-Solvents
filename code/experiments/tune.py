"""Optuna (TPE) hyper-parameter search on V_rec (training partition only).  Objective: the
pre-declared criterion J = AARD + 0.1 CVaR_1% on V_rec (seed 0).  Several workers can share a
study through Results/logs/optuna.db.
Usage: python tune.py <model: ts|cr|plain|xgb|rf|cat> <n_trials>"""
import sys, os, json, time, numpy as np, pandas as pd, optuna, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P
torch.set_num_threads(1); optuna.logging.set_verbosity(optuna.logging.WARNING)
kind, n_trials = sys.argv[1], int(sys.argv[2])
rec = D.load_records(); fit, val, test = D.split_dev(rec); eta = rec.eta_exp.values; y = rec.ln_eta.values
PP = {"a10_d20_gc40": dict(k_hba=10, k_hbd=20, k_gc=40), "a20_d40_gc10": dict(k_hba=20, k_hbd=40, k_gc=10), "a20_d40_gc20": dict(k_hba=20, k_hbd=40, k_gc=20)}
log = f"{D.ROOT}/Results/validation/tuning_{kind}.csv"


def objective(t):
    ppk = t.suggest_categorical("pp", list(PP)); X, sc, ctx, pre = P.prepare(rec, fit, PP[ppk])
    if kind in ("ts", "plain"):
        nl = t.suggest_int("n_layers", 2, 4); un = t.suggest_int("units", 128, 512, step=64)
        loss = t.suggest_categorical("loss", ["mse", "mix30", "mix70", "logcosh", "tail05", "tail10"])
        lmap = {"mse": dict(loss="mse"), "mix30": dict(loss="mix", alpha=0.3, c=0.1), "mix70": dict(loss="mix", alpha=0.7, c=0.1),
                "logcosh": dict(loss="logcosh", c=0.1), "tail05": dict(loss="tail", q=0.1, lam=0.5), "tail10": dict(loss="tail", q=0.1, lam=1.0)}
        hp = dict(model=kind, hidden=[un] * nl, dropout=t.suggest_float("dropout", 0.0, 0.3), lr=t.suggest_float("lr", 5e-4, 5e-3, log=True),
                  wd=t.suggest_float("wd", 1e-5, 1e-2, log=True), batch=t.suggest_categorical("batch", [32, 64]),
                  epochs=t.suggest_categorical("epochs", [400, 600, 800]), **lmap[loss])
        m, best, ep = D.train_one(X[fit], y[fit], sc, ctx, hp, 0, Xv=X[val], yv_eta=eta[val])
        p = np.exp(D.predict_ln([m], X[val], sc)[0]); hp["best_epoch"] = ep
    elif kind == "cr":
        loss = t.suggest_categorical("loss", ["mse", "mix30", "mix70", "logcosh"])
        lmap = {"mse": dict(loss="mse"), "mix30": dict(loss="mix", alpha=0.3, c=0.1), "mix70": dict(loss="mix", alpha=0.7, c=0.1), "logcosh": dict(loss="logcosh", c=0.1)}
        hp = dict(model="cr", hidden_A=[t.suggest_int("units_A", 32, 256, step=32)] * 2, hidden_D=[t.suggest_int("units_D", 64, 512, step=64)] * 2,
                  hidden_I=[t.suggest_int("units_I", 64, 256, step=64)] * 2, dropout=t.suggest_float("dropout", 0.0, 0.2),
                  lr=t.suggest_float("lr", 5e-4, 5e-3, log=True), wd=t.suggest_float("wd", 1e-5, 1e-2, log=True),
                  batch=t.suggest_categorical("batch", [32, 64]), epochs=t.suggest_categorical("epochs", [400, 600, 800]), **lmap[loss])
        m, best, ep = D.train_one(X[fit], y[fit], sc, ctx, hp, 0, Xv=X[val], yv_eta=eta[val])
        p = np.exp(D.predict_ln([m], X[val], sc)[0]); hp["best_epoch"] = ep
    else:
        if kind == "xgb":
            import xgboost as xgb
            hp = dict(n_estimators=t.suggest_int("n_estimators", 300, 3000, step=100), max_depth=t.suggest_int("max_depth", 3, 10),
                      learning_rate=t.suggest_float("learning_rate", 0.005, 0.2, log=True), subsample=t.suggest_float("subsample", 0.5, 1.0),
                      colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 1.0), min_child_weight=t.suggest_float("min_child_weight", 0.5, 10, log=True),
                      reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10, log=True), reg_alpha=t.suggest_float("reg_alpha", 1e-4, 1, log=True))
            m = xgb.XGBRegressor(**hp, n_jobs=1, random_state=0, tree_method="hist")
        elif kind == "rf":
            from sklearn.ensemble import RandomForestRegressor
            hp = dict(n_estimators=t.suggest_int("n_estimators", 200, 800, step=100), max_depth=t.suggest_categorical("max_depth", [None, 10, 20, 30]),
                      min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 5), max_features=t.suggest_float("max_features", 0.2, 1.0))
            m = RandomForestRegressor(**hp, n_jobs=1, random_state=0)
        else:
            from catboost import CatBoostRegressor
            hp = dict(iterations=t.suggest_int("iterations", 500, 3000, step=250), depth=t.suggest_int("depth", 4, 10),
                      learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True), l2_leaf_reg=t.suggest_float("l2_leaf_reg", 0.5, 20, log=True),
                      random_strength=t.suggest_float("random_strength", 0.1, 5, log=True), bagging_temperature=t.suggest_float("bagging_temperature", 0, 2))
            m = CatBoostRegressor(**hp, random_seed=0, verbose=0, thread_count=1, allow_writing_files=False)
        m.fit(X[fit], y[fit]); p = np.exp(m.predict(X[val])); hp["model"] = kind
    met = D.metrics(eta[val], p); J = D.criterion(eta[val], p)
    row = dict(trial=t.number, J=J, AARD=met["AARD"], CVaR1=met["CVaR1"], MaxARD=met["MaxARD"], pp=ppk, hp=json.dumps(hp))
    pd.DataFrame([row]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
    print(f"trial {t.number} J={J:.3f} AARD={met['AARD']:.3f} max={met['MaxARD']:.1f} pp={ppk} {hp}", flush=True)
    return J


st = optuna.create_study(study_name=f"v3_{kind}", direction="minimize", storage=f"sqlite:///{D.ROOT}/Results/logs/optuna.db",
                         load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=int(os.environ.get("SAMPLER_SEED", int(time.time()) % 1000)), n_startup_trials=8))
st.optimize(objective, n_trials=n_trials)
print("BEST", st.best_value, st.best_params)
