"""SHAP analysis of the network ensemble that carries all chemistry dependence of the final model
(the CR-TS-MLP ensemble, i.e. the prior of CR-TS-MLP-B; output = ln(eta / mPa s)).  The mixture-level
Bayesian update only shifts the coefficients of mixtures with training measurements and is not
attributed to inputs.

Settings (as in the manuscript): 50 background and 1,000 explained records drawn at random from the
training partition (seed 42).  Estimator: expected gradients (the estimand of shap.GradientExplainer),
computed deterministically with 32-point Gauss-Legendre quadrature along each background path; the
attributions satisfy completeness, sum_i phi_i(x) = f(x) - E_b f(b), checked below.
Outputs (Results/shap/):
  shap_values.npz                 per-record attributions
  table_S4_all_inputs.csv         every input: rank, mean |SHAP|, Mordred module / category, description
  table6_shap.csv                 temperature + ten leading non-temperature inputs
  grouped_attributions.csv        dependence-aware: attributions summed over input groups
                                  (composition x_HBA + x_HBD jointly, temperature, MW, class indicators,
                                  HBA descriptors, HBD descriptors, HBA / HBD group counts)
  cluster_attributions.csv        attributions summed over correlation clusters (|r| >= 0.8, training records)
  attribution_checks.json         additivity error and settings"""
import sys, os, json, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lib"))
import desvisc as D, pipeline as P
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
torch.set_num_threads(2)
OUT = f"{D.ROOT}/Results/shap"; os.makedirs(OUT, exist_ok=True)
rec = D.load_records()
_, SETS = P.load_sets(rec, f"{D.ROOT}/Model/preprocessors.json"); INDEX = json.load(open(f"{D.ROOT}/Model/model_index.json"))
CFG = json.load(open(f"{HERE}/../configs/final.json")); NET = {"CR": "CR-TS-MLP", "TS": "TS-MLP"}[CFG["final"]["prior"]]
X, sc, ctx, pre = SETS[INDEX[NET]["pp"]]; Xraw = pre.transform(P.candidates(rec)).values; cols = pre.columns
b = torch.load(f"{D.ROOT}/Model/{NET}.pt", weights_only=False); ms = []
for st in b["states"]:
    m = D.build(b["hp"], ctx); m.load_state_dict(st); m.eval(); ms.append(m)
f = lambda x: torch.stack([m(x) for m in ms]).mean(0) * sc.sy + sc.my
dev = np.where(rec.Set.values == "training")[0]; rng = np.random.RandomState(42)
ex = dev[rng.choice(len(dev), 1000, replace=False)]; bg = dev[rng.choice(len(dev), 50, replace=False)]
nodes, w = np.polynomial.legendre.leggauss(32); A_ = torch.tensor((nodes + 1) / 2, dtype=torch.float32); W_ = torch.tensor(w / 2, dtype=torch.float32)
BG = torch.tensor(X[bg]); XE = torch.tensor(X[ex]); sv = np.zeros((len(ex), len(cols)))
for s0 in range(0, len(XE), 10):
    xb = XE[s0:s0 + 10]; diff = xb[:, None, :] - BG[None]
    pts = (BG[None, :, None, :] + A_[None, None, :, None] * diff[:, :, None, :]).reshape(-1, len(cols)).requires_grad_(True)
    gr, = torch.autograd.grad(f(pts).sum(), pts)
    sv[s0:s0 + 10] = ((gr.reshape(len(xb), len(BG), len(A_), -1) * W_[None, None, :, None]).sum(2) * diff).mean(1).detach().numpy()
with torch.no_grad(): fx = f(XE).numpy(); fb = f(BG).numpy().mean()
add_err = np.abs(sv.sum(1) + fb - fx)
np.savez_compressed(f"{OUT}/shap_values.npz", shap=sv, X_std=X[ex], X_raw=Xraw[ex], rid=rec.rid.values[ex], features=np.array(cols), base=fb)

# ---- descriptions and categories
from mordred import Calculator, descriptors
meta = {}
for d in Calculator(descriptors, ignore_3D=False).descriptors:
    meta[str(d)] = (d.__class__.__module__.split(".")[-1], d.description())
gcl = pd.read_csv(f"{D.ROOT}/Dataset/compounds/gc_group_columns.csv").set_index("column").group.to_dict()
FIXED = {"T_K": ("Experimental condition", "Temperature (K)"), "x_HBA": ("Composition", "Mole fraction of the HBA"),
         "x_HBD": ("Composition", "Mole fraction of the HBD"), "MW_HBA": ("Molecular weight", "Molar mass of the HBA (RDKit; polymer: reported average)"),
         "MW_HBD": ("Molecular weight", "Molar mass of the HBD (RDKit; polymer: reported average)")}


def describe(c):
    if c in FIXED: return FIXED[c]
    if c.startswith("type_"): return ("DES type indicator", f"1 if the DES is Type {c[5:]} (Yu et al. classification)")
    if c.startswith("gc"):
        side = "HBA" if c.startswith("gcA") else "HBD"; kind = {"nr": "non-ring", "ring": "ring", "2nd": "second-order"}[c.split("_")[1]]
        return ("Group-contribution count", f"Number of {kind} group '{gcl.get(c, '?')}' in the {side} (Yu et al. decomposition)")
    side = "HBA" if c.startswith("hba") else "HBD"; name = c.split("_", 1)[1]; mod, desc = meta.get(name, ("Mordred", ""))
    return (mod, f"{desc} ({side})")


def display(c):
    if c in FIXED or c.startswith("type_"): return {"T_K": "Temperature"}.get(c, c)
    if c.startswith("gc"):
        return f"n[{gcl.get(c, c)}]_{'HBA' if c.startswith('gcA') else 'HBD'}" + ("(ring)" if "_ring_" in c else "")
    return f"{c.split('_', 1)[1]}_{'HBA' if c.startswith('hba') else 'HBD'}"


imp = pd.DataFrame({"feature": cols, "display": [display(c) for c in cols], "category": [describe(c)[0] for c in cols],
                    "description": [describe(c)[1] for c in cols], "mean_abs_shap": np.abs(sv).mean(0), "mean_shap": sv.mean(0),
                    "spearman_value_vs_shap": [pd.Series(Xraw[ex][:, j]).corr(pd.Series(sv[:, j]), method="spearman") for j in range(len(cols))]})
imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True); imp.insert(0, "rank", np.arange(1, len(imp) + 1))
imp.to_csv(f"{OUT}/table_S4_all_inputs.csv", index=False)
pd.concat([imp[imp.feature == "T_K"], imp[imp.feature != "T_K"].head(10)]).to_csv(f"{OUT}/table6_shap.csv", index=False)

# ---- dependence-aware views
def group_of(c):
    if c == "T_K": return "Temperature"
    if c in ("x_HBA", "x_HBD"): return "Composition (x_HBA, x_HBD jointly)"
    if c.startswith("MW_"): return "Molar masses"
    if c.startswith("type_"): return "DES class indicators"
    if c.startswith("gcA"): return "HBA group counts"
    if c.startswith("gcD"): return "HBD group counts"
    if c.startswith("hba"): return "HBA Mordred descriptors"
    return "HBD Mordred descriptors"


gmap = pd.Series([group_of(c) for c in cols], index=cols)
G = pd.DataFrame({g: sv[:, (gmap == g).values].sum(1) for g in gmap.unique()})
pd.DataFrame({"group": G.columns, "n_inputs": [int((gmap == g).sum()) for g in G.columns], "mean_abs_group_shap": np.abs(G).mean(0).values,
              "sum_of_member_mean_abs": [imp.set_index("feature").loc[gmap[gmap == g].index, "mean_abs_shap"].sum() for g in G.columns]}
             ).sort_values("mean_abs_group_shap", ascending=False).to_csv(f"{OUT}/grouped_attributions.csv", index=False)
R = np.corrcoef(Xraw[dev], rowvar=False); R = np.nan_to_num(R); dist = 1 - np.abs(R); np.fill_diagonal(dist, 0)
cl = fcluster(linkage(squareform(dist, checks=False), "average"), t=0.2, criterion="distance")
CL = []
for k in np.unique(cl):
    mem = [cols[j] for j in np.where(cl == k)[0]]
    CL.append(dict(cluster=int(k), n=len(mem), members="; ".join(display(c) for c in mem), mean_abs_cluster_shap=float(np.abs(sv[:, cl == k].sum(1)).mean())))
pd.DataFrame(CL).sort_values("mean_abs_cluster_shap", ascending=False).to_csv(f"{OUT}/cluster_attributions.csv", index=False)
chk = dict(explained=len(ex), background=len(bg), seed=42, quadrature_points=32, output=f"ln(eta/mPa s), {NET} ensemble mean",
           additivity_abs_error_mean=float(add_err.mean()), additivity_abs_error_max=float(add_err.max()), base_value=float(fb), n_inputs=len(cols))
json.dump(chk, open(f"{OUT}/attribution_checks.json", "w"), indent=2)
print(json.dumps(chk, indent=1)); print(imp.head(15)[["rank", "display", "category", "mean_abs_shap"]].round(4).to_string(index=False))
print(pd.read_csv(f"{OUT}/grouped_attributions.csv").round(4).to_string(index=False))
