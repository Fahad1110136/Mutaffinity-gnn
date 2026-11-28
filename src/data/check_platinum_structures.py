"""
Tests, for every usable row, the assumptions the graph builder will rely on:
  1. the mutated residue exists in the structure, with the expected amino acid
     (wild-type residue in a WT structure, mutant residue in a mutant structure)
  2. the ligand (HETATM, by 3-letter code) is present, and its bonds can be
     recovered from the SMILES in the Platinum CSV (RDKit template matching)
  3. how many residues fall inside 6 / 8 / 10 A of the ligand (pocket size)

    python src/data/check_platinum_structures.py

Output: data/processed/platinum_structure_qc.csv
"""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.spatial.distance import cdist

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
STRUCT = ROOT / "data" / "raw" / "platinum" / "structures"
PROC = ROOT / "data" / "processed"

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H",
}
CUTOFFS = (6.0, 8.0, 10.0)
_cache = {}


# ---------------------------------------------------------------- PDB reading
def read_pdb(pdb_id):
    """Minimal fixed-column PDB reader (first model, altloc ' ' or 'A', no H)."""
    key = pdb_id.upper()
    if key in _cache:
        return _cache[key]
    prot = defaultdict(list)    # (chain, resnum, icode) -> [(name, resname, xyz)]
    het = defaultdict(list)     # (resname, chain, resnum, icode) -> [(line, xyz)]
    for line in (STRUCT / f"{key}.pdb").read_text(errors="ignore").splitlines():
        rec = line[:6]
        if rec.startswith("ENDMDL"):
            break
        if rec not in ("ATOM  ", "HETATM") or line[16] not in " A":
            continue
        elem = line[76:78].strip() or line[12:16].strip().lstrip("0123456789")[:1]
        if elem.upper() in ("H", "D"):
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            resnum = int(line[22:26])
        except ValueError:
            continue
        chain, icode, resname = line[21], line[26].strip(), line[17:20].strip()
        if rec == "ATOM  ":
            prot[(chain, resnum, icode)].append((line[12:16].strip(), resname, xyz))
        elif resname != "HOH":
            het[(resname, chain, resnum, icode)].append((line, xyz))
    _cache[key] = (prot, het)
    return _cache[key]


# ---------------------------------------------------------------- checks
def residue_status(prot, chain_field, resnum, expected_aa):
    """ok | mismatch:<found> | missing_residue | missing_chain"""
    chains = [c for c in re.split(r"[,; ]+", str(chain_field)) if c and c != "nan"]
    present = {k[0] for k in prot}
    if chains and not (set(chains) & present):
        return "missing_chain"
    search = chains if chains else sorted(present)
    for ch in search:
        atoms = prot.get((ch, int(resnum), ""))
        if atoms:
            found = AA3.get(atoms[0][1], "?")
            return "ok" if found == expected_aa else f"mismatch:{found}"
    return "missing_residue"


def min_dist(a, b):
    return float(cdist(np.asarray(a), np.asarray(b)).min())


def ligand_copy(het, lig_code, mut_xyz):
    """All copies of the ligand; return the one closest to the mutated residue."""
    copies = [(k, v) for k, v in het.items() if k[0] == lig_code]
    if not copies:
        return None, 0
    if mut_xyz is not None:
        copies.sort(key=lambda kv: min_dist(mut_xyz, [x for _, x in kv[1]]))
    return copies[0], len(copies)


def template_ok(lines, smiles):
    """Can bond orders be recovered by matching the SMILES to the 3D heavy atoms?"""
    try:
        tpl = Chem.MolFromSmiles(smiles)
        mol = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n", sanitize=False, removeHs=False)
        if tpl is None or mol is None:
            return "parse_fail"
        if mol.GetNumHeavyAtoms() != tpl.GetNumHeavyAtoms():
            return f"atom_count:{mol.GetNumHeavyAtoms()}vs{tpl.GetNumHeavyAtoms()}"
        AllChem.AssignBondOrdersFromTemplate(tpl, mol)
        return "ok"
    except Exception:
        return "no_match"


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(PROC / "platinum_split.csv")
    df = df[df["use_for_finetune"]].reset_index()
    rows = []
    for _, r in df.iterrows():
        out = {"row": int(r["index"]), "mutation": r["mutation"], "pdb_wt": r["pdb_wt"],
               "pdb_mt": r["pdb_mt"], "ligand_id": r["ligand_id"]}
        role = "wt" if r["wt_file_exists"] else "mt" if r["mt_file_exists"] else "used"
        pid = {"wt": r["pdb_wt"], "mt": r["pdb_mt"], "used": r["pdb_used"]}[role]
        out["graph_role"], out["graph_pdb"] = role, pid
        prot, het = read_pdb(pid)

        # 1) residue numbering
        expected = r["mt_aa"] if role == "mt" else r["wt_aa"]
        out["res_status"] = residue_status(prot, r["chain"], r["resnum"], expected)
        mut_xyz = None
        if out["res_status"] == "ok":
            for ch in [c for c in re.split(r"[,; ]+", str(r["chain"])) if c] or [k[0] for k in prot]:
                atoms = prot.get((ch, int(r["resnum"]), ""))
                if atoms:
                    mut_xyz = [a[2] for a in atoms]
                    break

        # 2) ligand + bond orders
        lig, n_copies = ligand_copy(het, str(r["ligand_id"]).strip().upper(), mut_xyz)
        out["ligand_copies"] = n_copies
        if lig is None:
            out["ligand_status"] = "ligand_missing"
            rows.append(out)
            continue
        key, atoms = lig
        out["ligand_atoms"] = len(atoms)
        out["ligand_status"] = template_ok([a for a, _ in atoms], r["smiles"])
        lig_xyz = np.array([x for _, x in atoms])

        # 3) pocket size + distance cross-check
        res_min = {}
        for k, a in prot.items():
            res_min[k] = min_dist([x[2] for x in a], lig_xyz)
        d = np.array(list(res_min.values()))
        for c in CUTOFFS:
            out[f"pocket_{int(c)}A"] = int((d <= c).sum())
        out["protein_residues"] = len(prot)
        if mut_xyz is not None:
            out["dist_mut_lig_calc"] = round(min_dist(mut_xyz, lig_xyz), 2)
            out["dist_mut_lig_platinum"] = r["distance_to_lig"]
        rows.append(out)

    qc = pd.DataFrame(rows)
    qc["graph_ready"] = (qc["res_status"] == "ok") & (qc["ligand_status"] == "ok")
    qc.to_csv(PROC / "platinum_structure_qc.csv", index=False)

    n = len(qc)
    print(f"=== Platinum structure QC ({n} usable rows) ===")
    print("graph structure used:     ", qc["graph_role"].value_counts().to_dict())
    rs = qc["res_status"].str.split(":").str[0].value_counts()
    print("mutated-residue check:    ", rs.to_dict())
    mism = qc[qc["res_status"].str.startswith("mismatch")]["res_status"].value_counts().head(5)
    if len(mism):
        print("  most common mismatches: ", mism.to_dict())
    ls = qc["ligand_status"].str.split(":").str[0].value_counts()
    print("ligand/SMILES check:      ", ls.to_dict())
    print("rows with >1 ligand copy: ", int((qc["ligand_copies"] > 1).sum()))
    ok = qc[qc["graph_ready"]]
    print(f"\ngraph-ready rows:          {len(ok)} / {n}")
    for c in CUTOFFS:
        col = f"pocket_{int(c)}A"
        print(f"pocket residues within {c:>4.1f} A: median {ok[col].median():.0f}, "
              f"90th pct {ok[col].quantile(0.9):.0f}, max {ok[col].max():.0f}")
    both = qc.dropna(subset=["dist_mut_lig_calc", "dist_mut_lig_platinum"])
    if len(both):
        diff = (both["dist_mut_lig_calc"] - both["dist_mut_lig_platinum"].astype(float)).abs()
        print(f"mutated residue -> ligand distance vs Platinum: "
              f"median abs diff {diff.median():.2f} A, within 1 A for {(diff <= 1).mean():.0%}")
    print(f"saved -> {PROC / 'platinum_structure_qc.csv'}")


if __name__ == "__main__":
    main()