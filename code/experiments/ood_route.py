"""Route and bias-correct predictions for mixtures that are absent from the training partition.

Input: out-of-fold predictions of the mixture-held-out grouped CV inside the training partition
(Results/grouped_cv/pred_mixture_<name>.csv for the TS-MLP and the CR-TS-MLP).  No test record is used.
For every novelty class c of the held-out records (new_comp = same pair at another composition,
known_parts = HBA and HBD both seen but never paired, new_component = at least one unseen component)
and every candidate model, the residuals r = ln eta_exp - ln eta_pred give the AARD-optimal
multiplicative correction.  If r ~ N(mu, s^2), the shift that minimises E|exp(shift - r) - 1| is the
median of r under weights exp(-r), i.e. mu - s^2; it is estimated robustly as
    shift_c = median(r) - (1.4826 MAD(r))^2.
Candidates: TS-MLP, CR-TS-MLP and their equal-weight blend in ln eta.  The candidate with the lowest
corrected out-of-fold AARD is selected per class (pre-declared rule).
Writes Results/grouped_cv/ood_route.csv and code/configs/ood_route.json.
Usage: python ood_route.py <ts_name> <cr_name>"""
import sys, os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D
names = {"TS-MLP": sys.argv[1], "CR-TS-MLP": sys.argv[2]}
OOF = {m: pd.read_csv(f"{D.ROOT}/Results/grouped_cv/pred_mixture_{nm}.csv").dropna() for m, nm in names.items()}
b = OOF["TS-MLP"].merge(OOF["CR-TS-MLP"][["rid", "eta_pred"]], on="rid", suffixes=("", "_cr"))
b["eta_pred"] = np.sqrt(b.eta_pred * b.eta_pred_cr); OOF["TS+CR"] = b.drop(columns="eta_pred_cr")     # equal-weight blend in ln
rows, route = [], {}
for model, P in OOF.items():
    for c in ("new_comp", "known_parts", "new_component"):
        q = P[P.novelty == c]
        if not len(q): continue
        r = np.log(q.eta_exp.values) - np.log(q.eta_pred.values)
        mad = 1.4826 * np.median(np.abs(r - np.median(r))); s = float(np.median(r) - mad ** 2)
        a0 = D.aard(q.eta_exp.values, q.eta_pred.values); a1 = D.aard(q.eta_exp.values, q.eta_pred.values * np.exp(s))
        a1max = float(D.ard(q.eta_exp.values, q.eta_pred.values * np.exp(s)).max())
        rows.append(dict(model=model, novelty=c, N=len(q), median_r=float(np.median(r)), robust_sd=float(mad), shift=s,
                         AARD_raw=a0, AARD_shifted=a1, MaxARD_shifted=a1max))
R = pd.DataFrame(rows)
for c, g in R.groupby("novelty"):
    b = g.sort_values("AARD_shifted").iloc[0]; route[c] = dict(model=b.model, shift=round(float(b["shift"]), 6), robust_sd=round(float(b.robust_sd), 6), oof_AARD=round(float(b.AARD_shifted), 4), N=int(b.N))
R.to_csv(f"{D.ROOT}/Results/grouped_cv/ood_route.csv", index=False)
json.dump(route, open(f"{HERE}/../configs/ood_route.json", "w"), indent=1)
print(R.round(4).to_string(index=False)); print(json.dumps(route, indent=1))
