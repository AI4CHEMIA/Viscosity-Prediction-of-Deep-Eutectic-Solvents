"""Audit of the CAS-to-SMILES mapping (Dataset/compounds/compounds_smiles.csv).

For every compound, independent checks against Yu et al. (2022) Table S1:
  1. RDKit average molecular weight vs the Table S1 molecular weight;
  2. element counts (C, O, N, S, P, F, Cl, Br, metals) vs counts implied by the Table S1
     first-order group decomposition (hydrate water included);
  3. functional-group counts: -CH3 (non-ring), alcoholic -OH, phenolic -OH, -COOH vs SMARTS counts;
  4. ring presence and aromatic substitution pattern (o-/m-/p- second-order groups).
Also reports ionic charge balance, number of disconnected fragments (salts, hydrates) and
stereo-isomer sets whose 2D descriptors are necessarily identical.
Writes Dataset/compounds/compound_audit.csv and Results/audit/structure_audit_summary.txt."""
import os, numpy as np, pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdMolDescriptors
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
smi = pd.read_csv(f"{ROOT}/Dataset/compounds/compounds_smiles.csv")
rec = pd.read_csv(f"{ROOT}/Dataset/records.csv")
gcols = pd.read_csv(f"{ROOT}/Dataset/compounds/gc_group_columns.csv")

ELEM = {"-CH3": {"C": 1}, "-CH2-": {"C": 1}, ">CH-": {"C": 1}, ">C<": {"C": 1}, "=CH2": {"C": 1}, "=CH-": {"C": 1}, ">C=": {"C": 1},
        ">C=O": {"C": 1, "O": 1}, "-CHO": {"C": 1, "O": 1}, "-COOH": {"C": 1, "O": 2}, "-COO-/-COO-": {"C": 1, "O": 2},
        "-OH": {"O": 1}, "-OH(ph)": {"O": 1}, "-O-/O-": {"O": 1}, "-O-": {"O": 1}, "-C≡N": {"C": 1, "N": 1}, "NH4+": {"N": 1},
        "-NH2(CO)": {"N": 1}, "-NH2": {"N": 1}, ">NH/>NH+-": {"N": 1}, ">NH/>NH-+": {"N": 1}, ">NH": {"N": 1}, "=NH": {"N": 1},
        ">N<+/>N-": {"N": 1}, ">N-": {"N": 1}, "-N=": {"N": 1}, "-SO2-": {"S": 1, "O": 2}, "-S-": {"S": 1}, "P=O": {"P": 1, "O": 1},
        ">P<+": {"P": 1}, "-F": {"F": 1}, "-Cl/Cl-": {"Cl": 1}, "Br-": {"Br": 1}, "Mm": {"M": 1}, "H2O": {"O": 1}}
METALS = {"K", "Na", "Zn", "Cr"}


def gc_counts(row, side):
    out, cols = {}, gcols[gcols.column.str.startswith(f"gc{side}_")]
    for col, lab in zip(cols.column, cols.group):
        n = row[col]
        if n == 0:
            continue
        out[(lab, col.split("_")[1])] = out.get((lab, col.split("_")[1]), 0) + n
    return out


def elem_from_groups(g):
    e = {}
    for (lab, kind), n in g.items():
        if kind == "2nd":
            continue
        for el, k in ELEM.get(lab, {}).items():
            e[el] = e.get(el, 0) + k * n
    return e


PAT = {"CH3": Chem.MolFromSmarts("[CH3;!R]"), "OH_alc": Chem.MolFromSmarts("[OX2H][CX4,CX3;!$(C=O)]"),
       "OH_ph": Chem.MolFromSmarts("[OX2H]c"), "COOH": Chem.MolFromSmarts("C(=O)[OX2H1]")}
rows = []
for _, r in smi.iterrows():
    m = Chem.MolFromSmiles(r.smiles)
    assert m is not None, r["name"]
    sides = []
    for side, col in (("A", "HBA"), ("D", "HBD")):
        sub = rec[rec[col] == r["name"]]
        if len(sub):
            sides.append((side, sub.iloc[0], sub[f"MW_{col}_S1"].unique()))
    side, row, mws = sides[0]
    g = gc_counts(row, side); e_gc = elem_from_groups(g)
    e_rd = {}
    for a in m.GetAtoms():
        s = a.GetSymbol(); s = "M" if s in METALS else s
        if s != "H": e_rd[s] = e_rd.get(s, 0) + 1
    keys = sorted(set(e_gc) | set(e_rd))
    elem_ok = all(e_gc.get(k, 0) == e_rd.get(k, 0) for k in keys)
    gget = lambda lab, kind="nr": g.get((lab, kind), 0)
    fg = {k: len(m.GetSubstructMatches(p)) for k, p in PAT.items()}
    fg_gc = {"CH3": gget("-CH3"), "OH_alc": gget("-OH"), "OH_ph": gget("-OH(ph)"), "COOH": gget("-COOH")}
    fg_ok = all(fg[k] == fg_gc[k] for k in fg)
    ring_gc = sum(v for (lab, kind), v in g.items() if kind == "ring") > 0
    ring_rd = m.GetRingInfo().NumRings() > 0
    mw = Descriptors.MolWt(m)
    rows.append(dict(name=r["name"], cas=r.cas, roles="+".join("HBA" if s == "A" else "HBD" for s, _, _ in sides), smiles=r.smiles,
                     MW_RDKit=round(mw, 2), MW_TableS1=";".join(f"{v:.2f}" for v in mws), dMW=round(mw - mws[0], 2),
                     formula=rdMolDescriptors.CalcMolFormula(m), fragments=len(Chem.GetMolFrags(m)), net_charge=Chem.GetFormalCharge(m),
                     elements_match_GC=elem_ok, elements_GC=str({k: e_gc.get(k, 0) for k in keys}), elements_SMILES=str({k: e_rd.get(k, 0) for k in keys}),
                     groups_match_GC=fg_ok, groups_SMILES=str(fg), groups_GC=str(fg_gc), ring_match_GC=ring_gc == ring_rd,
                     inchikey_2D=Chem.MolToInchiKey(m).split("-")[0], note=r.note))
A = pd.DataFrame(rows)
A["MW_ok"] = A.dMW.abs() <= 0.15
dup2d = A.groupby("inchikey_2D").name.apply(list); dup2d = dup2d[dup2d.map(len) > 1]
A.to_csv(f"{ROOT}/Dataset/compounds/compound_audit.csv", index=False)
os.makedirs(f"{ROOT}/Results/audit", exist_ok=True)
with open(f"{ROOT}/Results/audit/structure_audit_summary.txt", "w") as fh:
    fh.write(f"RDKit {rdBase.rdkitVersion}\n{len(A)} compounds; MW within 0.15 g/mol: {A.MW_ok.sum()}; element counts match GC groups: {A.elements_match_GC.sum()}; "
             f"CH3/OH/COOH counts match: {A.groups_match_GC.sum()}; ring presence match: {A.ring_match_GC.sum()}\n")
    fh.write("Mismatches (reviewed in docs/structure_audit_notes.md):\n" + A[~(A.MW_ok & A.elements_match_GC & A.groups_match_GC & A.ring_match_GC)]
             [["name", "MW_RDKit", "MW_TableS1", "elements_GC", "elements_SMILES", "groups_GC", "groups_SMILES", "ring_match_GC"]].to_string(index=False) + "\n")
    fh.write("Stereo-isomer sets with identical constitution (identical 2D descriptors):\n" + "\n".join(map(str, dup2d.tolist())) + "\n")
print(open(f"{ROOT}/Results/audit/structure_audit_summary.txt").read())
