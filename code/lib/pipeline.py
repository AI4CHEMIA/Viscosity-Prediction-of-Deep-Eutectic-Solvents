"""Glue: fit the feature preprocessor and the scaler on a given set of TRAINING rows only and
return model-ready arrays for every row.  Preprocessor fits are cached on disk, keyed by the
training-row set and the preprocessing configuration."""
import os, json, hashlib, numpy as np, pandas as pd
import desvisc as D
from features import candidate_matrix, Preprocessor

CACHE = f"{D.ROOT}/Results/logs/pp_cache"; os.makedirs(CACHE, exist_ok=True)
_CAND = {}


def candidates(rec, with_3d=False):
    if with_3d not in _CAND: _CAND[with_3d] = candidate_matrix(rec, D.ROOT, with_3d)
    return _CAND[with_3d]


def prepare(rec, train_idx, pp_cfg, test_guard=True):
    """pp_cfg: dict(k_hba, k_hbd, k_gc, k_hba3d, k_hbd3d, ...).  Returns (X_all_scaled, scaler, ctx, pre)."""
    if test_guard:
        assert not (rec.Set.values[train_idx] == "test").any(), "test record passed to a fitting step"
    cfg = {**dict(k_hba=20, k_hbd=40, k_gc=0, k_hba3d=0, k_hbd3d=0), **pp_cfg}
    w3 = cfg["k_hba3d"] + cfg["k_hbd3d"] > 0; C = candidates(rec, w3)
    key = hashlib.md5((json.dumps(cfg, sort_keys=True) + ",".join(map(str, np.sort(train_idx)))).encode()).hexdigest()[:16]
    path = f"{CACHE}/{key}.json"
    if os.path.exists(path):
        pre = Preprocessor.from_dict(json.load(open(path)))
    else:
        pre = Preprocessor(**cfg).fit(C.iloc[train_idx], rec.ln_eta.values[train_idx]); json.dump(pre.to_dict(), open(path, "w"))
    Xraw = pre.transform(C).values
    sc = D.Scaler(Xraw[train_idx], rec.ln_eta.values[train_idx])
    return sc.x(Xraw), sc, D.Ctx(pre.columns, sc), pre


def pp_tag(cfg):
    """Short label of a preprocessing configuration, e.g. a10_d20_gc40 (+ _3d<a>_<d> if 3D pools are used)."""
    c = {**dict(k_hba=20, k_hbd=40, k_gc=0, k_hba3d=0, k_hbd3d=0), **cfg}
    t = f"a{c['k_hba']}_d{c['k_hbd']}_gc{c['k_gc']}"
    if c["k_hba3d"] + c["k_hbd3d"]: t += f"_3d{c['k_hba3d']}_{c['k_hbd3d']}"
    if c.get("drop"): t += "_drop-" + "-".join(c["drop"])
    return t


def load_sets(rec, path):
    """Rebuild the model-ready arrays for every stored preprocessing set (Model/preprocessors.json)."""
    PP = json.load(open(path)); out = {}
    for tag, d in PP["sets"].items():
        pre = Preprocessor.from_dict(d["preprocessor"]); sc = D.Scaler.from_dict(d["scaler"])
        C = candidates(rec, any(c.startswith(("hba3d", "hbd3d")) for c in pre.columns))
        out[tag] = (sc.x(pre.transform(C).values), sc, D.Ctx(pre.columns, sc), pre)
    return PP, out
