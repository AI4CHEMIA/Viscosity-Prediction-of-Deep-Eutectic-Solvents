"""Build the record table from Yu et al. (2022) Table S1 (2,229 records), with no target-based
filtering.  Columns: record id, Table S1 number, DES type, HBA/HBD names and CAS, HBA mole
fraction, T, experimental viscosity, GC prediction (eta_cal), Yu partition (Set), literature source,
and grouping keys (mixture, pair, HBA, HBD, source).  The GC group counts of both components are
kept as candidate structural inputs (they are structural descriptors, not GC predictions)."""
import os, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
d = pd.read_excel(f"{ROOT}/Dataset/raw/Table_S1_Yu2022_DES_viscosity.xlsx", sheet_name=0, header=None)
hdr = d.iloc[7]; body = d.iloc[8:]; body = body[body[1].notna()].reset_index(drop=True)
strip = lambda s: str(s).strip()
roman = {"Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III", "Ⅳ": "IV", "Ⅴ": "V"}
rec = pd.DataFrame({
    "rid": np.arange(len(body)), "S1_No": body[1].astype(int), "Type": body[0].map(strip).map(lambda s: roman.get(s, s)),
    "HBA": body[2].map(strip), "HBA_CAS": body[3].map(strip), "x_HBA": body[4].astype(float), "MW_HBA_S1": body[5].astype(float),
    "HBD": body[51].map(strip), "HBD_CAS": body[52].map(strip), "x_HBD": body[53].astype(float), "MW_HBD_S1": body[54].astype(float),
    "Set": body[105].map(strip), "Ref": body[106].map(strip), "T_K": body[107].astype(float),
    "eta_exp": body[108].astype(float), "eta_GC": body[109].astype(float)})
assert len(rec) == 2229 and rec.Set.value_counts().to_dict() == {"training": 1486, "test": 743}
rec["mixture"] = rec.HBA + " | " + rec.HBD + " | x=" + rec.x_HBA.round(4).astype(str)
rec["pair"] = rec.HBA + " | " + rec.HBD
groups = {}
for side, c0, c1 in (("A", 6, 51), ("D", 55, 100)):
    for c in range(c0, c1):
        lab = strip(hdr[c]); ring = "ring" if (side == "A" and 36 <= c <= 45) or (side == "D" and 85 <= c <= 94) else ("2nd" if (side == "A" and c >= 46) or (side == "D" and c >= 95) else "nr")
        groups[f"gc{side}_{ring}_{c - c0:02d}"] = (lab, body[c].fillna(0).astype(float).values)
G = pd.DataFrame({k: v for k, (lab, v) in groups.items()})
pd.DataFrame({"column": list(groups), "group": [lab for lab, _ in groups.values()]}).to_csv(f"{ROOT}/Dataset/compounds/gc_group_columns.csv", index=False)
rec = pd.concat([rec, G], axis=1)
rec.to_csv(f"{ROOT}/Dataset/records.csv", index=False)
print(f"{len(rec)} records | {rec.Set.value_counts().to_dict()} | {rec.mixture.nunique()} mixtures, {rec.pair.nunique()} pairs, "
      f"{rec.HBA.nunique()} HBAs, {rec.HBD.nunique()} HBDs, {rec.Ref.nunique()} sources | x_HBA+x_HBD max dev {abs(rec.x_HBA + rec.x_HBD - 1).max():.3g}")
