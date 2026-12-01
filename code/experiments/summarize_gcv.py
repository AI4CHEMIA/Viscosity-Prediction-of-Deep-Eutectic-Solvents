"""Summary table of the grouped validation (training partition only).
GC values: the Yu et al. GC parameters were regressed on the whole training partition, so on these
held-out records GC is an in-sample reference, not a held-out prediction (stated in Fig. 8 caption).
Writes Results/grouped_cv/grouped_cv_summary.csv and gc_on_heldout.csv."""
import sys, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D
rec = D.load_records(); eta = rec.eta_exp.values; G = f"{D.ROOT}/Results/grouped_cv"
g = pd.read_csv(f"{G}/gcv_log.csv"); top = g[g.novelty.isna()].drop_duplicates(["name", "grouping"], keep="last")
rows = []
for by in ("mixture", "pair", "HBA", "HBD", "Ref"):
    folds = D.group_folds(rec, by); ho = np.concatenate([h for _, h in folds])
    nov = np.empty(len(rec), object)
    for tr, h in folds: nov[h] = D.novelty(rec, tr, h)
    rows.append(dict(grouping=by, N=len(ho), n_groups=int(rec[by].values[ho].size and len(set(rec[by].values[ho]))), GC_AARD=D.aard(eta[ho], rec.eta_GC.values[ho]), GC_MedARD=float(np.median(D.ard(eta[ho], rec.eta_GC.values[ho]))),
                     **{f"heldout_{c}": int((nov[ho] == c).sum()) for c in D.NOVELTY}))
pd.DataFrame(rows).to_csv(f"{G}/gc_on_heldout.csv", index=False)
S = top.pivot_table(index="name", columns="grouping", values="AARD").round(3)
S1 = top.pivot_table(index="name", columns="grouping", values="MedARD").round(2).add_suffix(" median")
S2 = top.pivot_table(index="name", columns="grouping", values="MaxARD").round(1).add_suffix(" max")
S3 = top.pivot_table(index="name", columns="grouping", values="over30").round(1).add_suffix(" %>30")
out = pd.concat([S, S1, S2, S3], axis=1); out.to_csv(f"{G}/grouped_cv_summary.csv"); print(out.to_string()); print(pd.DataFrame(rows).to_string(index=False))
