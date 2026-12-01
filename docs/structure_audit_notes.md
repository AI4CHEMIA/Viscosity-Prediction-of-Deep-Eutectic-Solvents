# Structure audit (reviewer 1, point 18)

All 111 compounds of Table S1 were re-encoded by hand from name and CAS number
(`Dataset/compounds/compounds_smiles.csv`) and audited by `code/featurization/02_audit_structures.py`
against four independent pieces of information in Table S1: the reported molar mass, the element
counts implied by the GC group decomposition, the CH3 / alcohol OH / phenol OH / COOH group counts, and
the presence of ring groups. Result (`Results/audit/structure_audit_summary.txt`, `Dataset/compounds/compound_audit.csv`):

| Check | Agreement |
|---|---|
| Molar mass within 0.15 g/mol | 109 / 111 |
| Element counts implied by the GC groups | 99 / 111 |
| CH3, OH and COOH group counts | 109 / 111 |
| Ring presence | 105 / 111 |

## Encoding rules

| Issue | Rule applied |
|---|---|
| Ionic compounds | Salts are written with their counterion as a disconnected fragment (e.g. `C[N+](C)(C)CCO.[Cl-]`); Mordred descriptors are computed on the whole salt. |
| Hydrates | Water of crystallisation is kept (CrCl3·6H2O written with six H2O fragments, MW 266.44). |
| Stereochemistry | Stereo-descriptors follow the name (L-, D-); DL forms and racemates carry no stereo. 2D descriptors are identical for D/DL-camphor, DL/L-lactic acid, DL/L-menthol, D-ribose/D-xylose and D-glucose/D-mannose; these pairs are distinguished only by the GC inputs and by the record identity. |
| Sugars | Pyranose ring forms (the crystalline forms). The GC decomposition of Table S1 treats them as open chains (ring-presence mismatch for five sugars). |
| Polymer | Polyethylene glycol is encoded as HO(CH2CH2O)15H (678.8 g/mol) for the descriptors; the MW input uses the reported average, 697.61 g/mol. |
| Metal salts | The GC scheme lumps the metal into one "M" group, so element counts cannot match for CrCl3·6H2O, K2CO3, sodium dodecanoate and ZnCl2 (expected, not an error). |

## Disagreements traced to Table S1

| Compound | Observation | Action |
|---|---|---|
| Tetraethylammonium p-toluenesulfonate | RDKit MW 301.45 (C15H27NO3S) vs 322.37 in Table S1 | Structure kept (it matches name and CAS); MW input = 301.45 |
| Benzyldimethyl(2-hydroxyethyl)ammonium chloride | GC groups imply 12 C, 2 O, 3 CH3; the structure has 11 C, 1 O, 2 CH3 (MW agrees, 215.72) | Structure kept; GC counts kept as published |
| 1,2-Butanediol, 2-methoxyphenol | GC groups imply one O too many (a phenolic OH group for 1,2-butanediol) | Structure kept; GC counts kept as published |
| 2,2,2-Trifluoroacetamide, coumarin | GC groups imply one C too many; trifluoroacetamide is assigned a ring group | Structure kept; GC counts kept as published |
| Ibuprofen | GC groups imply one N | Structure kept; GC counts kept as published |
| Oleic acid | GC groups imply 10 C instead of 18 | Structure kept; GC counts kept as published |

The GC group counts are used exactly as published, because they are the inputs of the GC benchmark
and changing them would change the benchmark itself. The Mordred descriptors always come from the
audited structures.

## 3D descriptors

Conformers: RDKit ETKDGv3 (randomSeed 42; fall-backs 43, 44, then 42 with random coordinates), explicit
hydrogens, UFF optimisation (maxIters 2000). All 111 compounds embedded and optimised
(`Dataset/descriptors/conformer_log.csv`). Mordred's 3D-only descriptors (213: CPSA, geometrical
indices, gravitational index, moments of inertia, PBF, MoRSE) are separated from the 2D set by
computing the calculator with and without `ignore_3D`; the MOE-type VSA descriptors (PEOE_VSA, SMR_VSA,
SlogP_VSA, EState_VSA, VSA_EState) are 2D in Mordred (Labute approximate surface areas from the
molecular graph) and are therefore in the 2D pool. The 3D pool enters only the ablation A7
(`code/experiments/ablation.sh`).

Software: RDKit 2026.09.2, mordredcommunity 2.0.7, NumPy 2.5.3, Python 3.13.18.
