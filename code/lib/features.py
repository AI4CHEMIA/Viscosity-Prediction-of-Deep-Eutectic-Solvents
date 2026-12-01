"""Leakage-free featurisation.

candidate_matrix(records)  -> label-free per-record candidate inputs:
    forced : T_K, x_HBA, x_HBD, MW_HBA, MW_HBD, type_I..type_V
    pools  : hba_<Mordred 2D>, hbd_<Mordred 2D>, gcA_*/gcD_* (Yu et al. group counts),
             optionally hba3d_/hbd3d_ (3D-only Mordred descriptors, ablation)
Preprocessor.fit(C_fit, y_fit)  -- every statistic from the FITTING records only:
    1. missingness per column (drop if > max_missing), imputation medians
    2. drop constant columns and exact duplicates
    3. supervised relevance: mean of normalised ranks of RF impurity importance, F-score and mutual
       information with ln(eta)  (RF: 300 trees, seed 0; MI: seed 0)
    4. greedy correlation filter |r| > r_max in descending relevance (per pool)
    5. keep the top-k of each pool (k_hba, k_hbd, k_gc, k_3d)
Preprocessor.transform(C) -> selected columns (imputed with fitting medians).
Standardisation is done by the model code with fitting-subset statistics."""
import json, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression, mutual_info_regression

FORCED = ["T_K", "x_HBA", "x_HBD", "MW_HBA", "MW_HBD", "type_I", "type_II", "type_III", "type_IV", "type_V"]
POOLS = {"hba": "hba_", "hbd": "hbd_", "gc": "gc", "hba3d": "hba3d_", "hbd3d": "hbd3d_"}
POLYMER_MW = {"Polyethylene glycol": 697.61}     # reported average molar mass used for the MW input


def candidate_matrix(rec, root, with_3d=False):
    d2 = pd.read_csv(f"{root}/Dataset/descriptors/mordred_2d.csv").set_index("name")
    aud = pd.read_csv(f"{root}/Dataset/compounds/compound_audit.csv").set_index("name")
    mw = {n: POLYMER_MW.get(n, aud.loc[n, "MW_RDKit"]) for n in aud.index}
    C = pd.DataFrame({"T_K": rec.T_K.values, "x_HBA": rec.x_HBA.values, "x_HBD": rec.x_HBD.values,
                      "MW_HBA": rec.HBA.map(mw).values, "MW_HBD": rec.HBD.map(mw).values})
    for t in ["I", "II", "III", "IV", "V"]:
        C[f"type_{t}"] = (rec.Type.values == t).astype(float)
    parts = [C, d2.loc[rec.HBA].add_prefix("hba_").reset_index(drop=True), d2.loc[rec.HBD].add_prefix("hbd_").reset_index(drop=True),
             rec[[c for c in rec.columns if c.startswith("gc")]].reset_index(drop=True)]
    if with_3d:
        d3 = pd.read_csv(f"{root}/Dataset/descriptors/mordred_3d_only.csv").set_index("name")
        parts += [d3.loc[rec.HBA].add_prefix("hba3d_").reset_index(drop=True), d3.loc[rec.HBD].add_prefix("hbd3d_").reset_index(drop=True)]
    return pd.concat(parts, axis=1)


def pool_of(col):
    for p in ("hba3d", "hbd3d", "hba", "hbd"):
        if col.startswith(POOLS[p]):
            return p
    return "gc" if col.startswith("gc") else None


class Preprocessor:
    def __init__(self, k_hba=20, k_hbd=40, k_gc=0, k_hba3d=0, k_hbd3d=0, max_missing=0.05, r_max=0.95, seed=0, drop=()):
        self.k = dict(hba=k_hba, hbd=k_hbd, gc=k_gc, hba3d=k_hba3d, hbd3d=k_hbd3d)
        self.max_missing, self.r_max, self.seed = max_missing, r_max, seed
        self.forced = [c for c in FORCED if c not in set(drop)]; self.drop = list(drop)

    def fit(self, C, y):
        C = C.astype(float); n = len(C)
        pools = {p: [c for c in C.columns if pool_of(c) == p] for p in self.k if self.k[p] > 0}
        cand = [c for cs in pools.values() for c in cs]
        miss = C[cand].isna().mean()
        cand = [c for c in cand if miss[c] <= self.max_missing]
        self.medians = C[self.forced + cand].median()
        X = C[cand].fillna(self.medians[cand])
        nun = X.nunique(); cand = [c for c in cand if nun[c] > 1]
        X = X[cand].T.drop_duplicates().T; cand = list(X.columns)
        if not cand:
            self.relevance = pd.Series(dtype=float); self.selected = {p: [] for p in pools}; self.columns = list(self.forced)
            self.n_fit, self.n_candidates = n, 0; return self
        rf = RandomForestRegressor(n_estimators=300, max_features=0.3, min_samples_leaf=2, n_jobs=2, random_state=self.seed).fit(X.values, y)
        f, _ = f_regression(X.values, y); f = np.nan_to_num(f)
        mi = mutual_info_regression(X.values, y, random_state=self.seed)
        rank = lambda v: pd.Series(v, index=cand).rank(pct=True)
        self.relevance = ((rank(rf.feature_importances_) + rank(f) + rank(mi)) / 3).sort_values(ascending=False)
        corr = np.abs(np.corrcoef(X.values, rowvar=False)); corr = pd.DataFrame(np.nan_to_num(corr), index=cand, columns=cand)
        self.selected = {}
        for p, cols in pools.items():
            keep = []
            for c in self.relevance.index:
                if c not in cols or c not in corr.index:
                    continue
                if all(corr.loc[c, k] <= self.r_max for k in keep):
                    keep.append(c)
                if len(keep) >= self.k[p]:
                    break
            self.selected[p] = keep
        self.columns = self.forced + [c for p in pools for c in self.selected[p]]
        self.n_fit, self.n_candidates = n, len(cand)
        return self

    def transform(self, C):
        return C[self.columns].astype(float).fillna(self.medians[self.columns])

    def to_dict(self):
        return dict(k=self.k, max_missing=self.max_missing, r_max=self.r_max, seed=self.seed, drop=self.drop, columns=self.columns,
                    medians=self.medians[self.columns].to_dict(), selected=self.selected, n_fit=self.n_fit, n_candidates=self.n_candidates,
                    relevance_top=self.relevance.head(200).round(5).to_dict() if len(self.relevance) else {})

    @classmethod
    def from_dict(cls, d):
        p = cls.__new__(cls); p.k, p.max_missing, p.r_max, p.seed = d["k"], d["max_missing"], d["r_max"], d["seed"]
        p.columns, p.selected = d["columns"], d["selected"]; p.medians = pd.Series(d["medians"])
        p.drop = d.get("drop", []); p.n_fit = d.get("n_fit"); p.n_candidates = d.get("n_candidates")
        p.relevance = pd.Series(d.get("relevance_top", {}), dtype=float); p.forced = [c for c in FORCED if c not in set(p.drop)]
        return p
