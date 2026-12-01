"""Mordred descriptors for every compound (label-free: structures only, no records involved).

* 2D descriptors (Calculator(descriptors, ignore_3D=True), 1,613 descriptors): deterministic; used by
  the main pipeline.
* 3D-only descriptors (CPSA, geometrical, MoRSE, ...; the difference between the ignore_3D=False and
  ignore_3D=True sets): computed on one conformer per compound, embedded with ETKDGv3
  (randomSeed = 42; fallbacks: seeds 43, 44, then seed 42 with random-coordinate starts) and UFF-optimised (maxIters = 2000).
  Embedding / optimisation failures are recorded.  Used only in the ablation that adds 3D descriptors.
Errors returned by Mordred are stored as NaN (never label-encoded).
Writes Dataset/descriptors/mordred_2d.csv, mordred_3d_only.csv and descriptor_metadata.json."""
import os, json, platform, numpy as np, pandas as pd, rdkit
from importlib.metadata import version
from rdkit import Chem
from rdkit.Chem import AllChem
from mordred import Calculator, descriptors
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
smi = pd.read_csv(f"{ROOT}/Dataset/compounds/compounds_smiles.csv")
calc2 = Calculator(descriptors, ignore_3D=True)
calc3 = Calculator(descriptors, ignore_3D=False)
names2 = [str(d) for d in calc2.descriptors]
only3 = [d for d in calc3.descriptors if str(d) not in set(names2)]
calc3only = Calculator(only3, ignore_3D=False)


import warnings; warnings.filterwarnings("ignore")


def to_float(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan


rows2, rows3, emb = [], [], []
for _, r in smi.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    rows2.append([to_float(v) for v in calc2(m)])
    mh = Chem.AddHs(m); status = "failed"; seed_used = None
    for seed, rnd in ((42, False), (43, False), (44, False), (42, True)):
        p = AllChem.ETKDGv3(); p.randomSeed = seed; p.useRandomCoords = rnd
        if AllChem.EmbedMolecule(mh, p) == 0:
            seed_used = seed
            try:
                rc = AllChem.UFFOptimizeMolecule(mh, maxIters=2000)
                status = "embedded+UFF" if rc == 0 else "embedded+UFF(not converged)"
            except Exception as e:
                status = f"embedded, UFF failed ({type(e).__name__})"
            break
    if seed_used is None:
        rows3.append([np.nan] * len(only3))
    else:
        rows3.append([to_float(v) for v in calc3only(mh)])
    emb.append(dict(name=r["name"], conformer_status=status, seed=seed_used, random_coords=bool(seed_used is not None and rnd)))
D2 = pd.DataFrame(rows2, columns=names2); D2.insert(0, "name", smi["name"].values)
D3 = pd.DataFrame(rows3, columns=[str(d) for d in only3]); D3.insert(0, "name", smi["name"].values)
os.makedirs(f"{ROOT}/Dataset/descriptors", exist_ok=True)
D2.to_csv(f"{ROOT}/Dataset/descriptors/mordred_2d.csv", index=False)
D3.to_csv(f"{ROOT}/Dataset/descriptors/mordred_3d_only.csv", index=False)
E = pd.DataFrame(emb); E.to_csv(f"{ROOT}/Dataset/descriptors/conformer_log.csv", index=False)
meta = dict(rdkit=rdkit.__version__, mordredcommunity=version("mordredcommunity"), numpy=np.__version__, python=platform.python_version(),
            n_compounds=len(smi), n_2d=len(names2), n_3d_only=len(only3), embedding="ETKDGv3, randomSeed 42 (fallback 43, 44, then 42 with useRandomCoords), AddHs, UFF maxIters 2000",
            conformer_status=E.conformer_status.value_counts().to_dict(),
            nan_fraction_2d=float(np.isnan(D2.iloc[:, 1:].values).mean()), nan_fraction_3d=float(np.isnan(D3.iloc[:, 1:].values).mean()))
json.dump(meta, open(f"{ROOT}/Dataset/descriptors/descriptor_metadata.json", "w"), indent=2)
print(json.dumps(meta, indent=1)); print(E[E.conformer_status != "embedded+UFF"].to_string(index=False))
