"""
Run from the project root:
    python src/data/build_labels.py

Outputs (data/processed/):
    pdbbind_labels.csv   one row per PDBbind complex, affinity in molar and pAffinity
    platinum_ddg.csv     one row per Platinum measurement, with ddG (kcal/mol)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

R_KCAL = 0.0019872041   # gas constant, kcal / (mol K)
T_DEFAULT = 298.15      # K (Platinum temperatures are mostly "NR")
UNIT_TO_M = {"fM": 1e-15, "pM": 1e-12, "nM": 1e-9, "uM": 1e-6, "mM": 1e-3, "M": 1.0}

PDB_ID = re.compile(r"^[0-9][A-Za-z0-9]{3}$")


# --------------------------------------------------------------------------
# Platinum
# --------------------------------------------------------------------------
def valid_pdb(x):
    """Return the lowercase PDB id, or None for NO / NR / NaN / junk."""
    if isinstance(x, str) and PDB_ID.match(x.strip()):
        return x.strip().lower()
    return None


def build_platinum():
    path = RAW / "platinum" / "platinum_flat_file.csv"
    struct_dir = RAW / "platinum" / "structures"
    df = pd.read_csv(path)
    n0 = len(df)

    out = pd.DataFrame({
        "mutation": df["mutation"],
        "chain": df["affin.chain"],
        "ligand_id": df["affin.lig_id"].astype(str),
        "ligand_name": df["affin.lig_name"],
        "smiles": df["lig.canonical_smiles"],
        "uniprot": df["mut.uniprot"],
        "protein": df["prot.molecule_name"],
        "affinity_type": df["affin.unit"],
        "method": df["affin.exptal_method"],
        "pmid": df["mut.pmid"],
        "in_binding_site": df["mut.in_binding_site"].astype(str).str.upper().eq("YES"),
        "distance_to_lig": pd.to_numeric(df["mut.distance_to_lig"], errors="coerce"),
        "pdb_used": df["affin.pdb_id"].map(valid_pdb),
        "pdb_wt": df["mut.wt_pdb"].map(valid_pdb),
        "pdb_mt": df["mut.mt_pdb"].map(valid_pdb),
    })

    # Constants are in the same (unspecified but identical) unit for wt and mt,
    # so the unit cancels in the ratio.
    k_wt = pd.to_numeric(df["affin.k_wt"], errors="coerce")
    k_mt = pd.to_numeric(df["affin.k_mt"], errors="coerce")
    good = (k_wt > 0) & (k_mt > 0)
    out["k_wt"], out["k_mt"] = k_wt, k_mt

    # ddG = dG_mut - dG_wt = RT ln(K_mut / K_wt)
    # positive -> mutation WEAKENS binding (larger Kd/Ki), negative -> strengthens
    out["ddg"] = np.where(good, R_KCAL * T_DEFAULT * np.log(k_mt / k_wt), np.nan)

    # Sanity check against Platinum's own fold_change column
    fc = pd.to_numeric(df["affin.fold_change"], errors="coerce")
    chk = good & fc.notna() & (fc != 0) & (out["ddg"] != 0)
    agree = (np.sign(out["ddg"][chk]) == -np.sign(fc[chk])).mean() if chk.any() else float("nan")

    # Mutation parsing (single point mutations only, e.g. I84V)
    parsed = out["mutation"].astype(str).str.extract(r"^([A-Z])(-?\d+)([A-Z])$")
    out["wt_aa"], out["resnum"], out["mt_aa"] = parsed[0], pd.to_numeric(parsed[1]), parsed[2]
    out["single_point"] = (
        df["mut.is_single_point"].astype(str).str.upper().eq("YES") & parsed[0].notna()
    )

    # Which structure files actually exist on disk?
    def exists(pid):
        return isinstance(pid, str) and (struct_dir / f"{pid.upper()}.pdb").exists()

    out["wt_file_exists"] = out["pdb_wt"].map(exists)
    out["mt_file_exists"] = out["pdb_mt"].map(exists)
    out["used_file_exists"] = out["pdb_used"].map(exists)

    out["group"] = out["uniprot"].fillna(out["protein"]).astype(str)
    out["use_for_finetune"] = (
        out["single_point"] & out["ddg"].notna()
        & (out["wt_file_exists"] | out["mt_file_exists"] | out["used_file_exists"])
    )

    out.to_csv(OUT / "platinum_ddg.csv", index=False)

    print("=== Platinum ===")
    print(f"rows in CSV:                 {n0}")
    print(f"rows with valid k_wt/k_mt:   {int(good.sum())}")
    print(f"single point mutations:      {int(out['single_point'].sum())}")
    print(f"usable for fine-tuning:      {int(out['use_for_finetune'].sum())}")
    print(f"ddG sign agrees with Platinum fold_change: {agree:.1%}  (expect ~100%)")
    u = out[out["use_for_finetune"]]
    print(f"unique proteins (UniProt):   {u['group'].nunique()}")
    print("largest groups:", u["group"].value_counts().head(5).to_dict())
    print("ddG (kcal/mol) summary:\n", u["ddg"].describe().round(2).to_string())
    print(f"saved -> {OUT / 'platinum_ddg.csv'}")
    return out


# --------------------------------------------------------------------------
# PDBbind
# --------------------------------------------------------------------------
LINE = re.compile(
    r"^(\w{4})\s+(\S+)\s+(\d{4})\s+(Kd|Ki|IC50)\s*(<=|>=|=|<|>|~)\s*"
    r"([0-9.]+(?:[eE][-+]?\d+)?)\s*(fM|pM|nM|uM|mM|M)\s*//\s*(.*)$"
)


def build_pdbbind(platinum_df):
    idx = RAW / "pdbbind" / "index" / "INDEX_general_PL.2020R1.lst"
    rows, skipped = [], 0
    for line in idx.read_text(errors="ignore").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = LINE.match(line.strip())
        if not m:
            skipped += 1
            continue
        code, res, year, typ, rel, val, unit, rest = m.groups()
        molar = float(val) * UNIT_TO_M[unit]
        rows.append({
            "pdb_id": code.lower(),
            "resolution": pd.to_numeric(res, errors="coerce"),  # "NMR" -> NaN
            "year": int(year),
            "affinity_type": typ,
            "relation": rel,
            "value_molar": molar,
            "p_affinity": -np.log10(molar) if molar > 0 else np.nan,
            "incomplete_ligand": "incomplete ligand" in rest.lower(),
            "note": rest,
        })
    df = pd.DataFrame(rows)

    # Leakage guard: PDB ids that Platinum uses for fine-tuning/testing
    plat_ids = set()
    for c in ("pdb_used", "pdb_wt", "pdb_mt"):
        plat_ids |= set(platinum_df[c].dropna())
    df["in_platinum"] = df["pdb_id"].isin(plat_ids)

    # Exact Kd/Ki only for pre-training (IC50 and inequalities are noisier)
    df["pretrain_ok"] = (
        df["affinity_type"].isin(["Kd", "Ki"]) & df["relation"].eq("=")
        & ~df["incomplete_ligand"] & ~df["in_platinum"]
        & df["p_affinity"].between(2, 12)
    )
    df.to_csv(OUT / "pdbbind_labels.csv", index=False)

    print("\n=== PDBbind ===")
    print(f"parsed rows:                 {len(df)}   (lines not matching the pattern: {skipped})")
    print("by affinity type:", df["affinity_type"].value_counts().to_dict())
    print("by relation:     ", df["relation"].value_counts().to_dict())
    print(f"incomplete-ligand entries:   {int(df['incomplete_ligand'].sum())}")
    print(f"overlap with Platinum PDBs:  {int(df['in_platinum'].sum())}  (excluded from pre-training)")
    print(f"usable for pre-training:     {int(df['pretrain_ok'].sum())}")
    print("pAffinity summary:\n", df.loc[df['pretrain_ok'], 'p_affinity'].describe().round(2).to_string())
    print(f"saved -> {OUT / 'pdbbind_labels.csv'}")
    return df


if __name__ == "__main__":
    plat = build_platinum()
    build_pdbbind(plat)