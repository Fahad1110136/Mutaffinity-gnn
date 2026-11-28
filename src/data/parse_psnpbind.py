"""
Nothing is extracted to disk: each target .tar.gz is read once, in order.

    python src/data/parse_psnpbind.py --targets 1owh   # quick test on one archive
    python src/data/parse_psnpbind.py                  # all 26 archives (resumable)
    python src/data/parse_psnpbind.py --merge-only     # just rebuild the final tables

Per target, written to data/interim/psnpbind/:
    <target>_scores.csv     variant, ligand, vina_score      (best pose, kcal/mol)
    <target>_variants.csv   variant, n_mutations, mutations  (derived from structures)

Final tables, written to data/processed/:
    psnpbind_scores.csv     every (target, variant, ligand) docking score
    psnpbind_ddg.csv        variant-vs-WT pairs: ddg_vina = score_variant - score_WT
                            (kcal/mol, positive = weaker predicted binding)
"""
import argparse
import re
import tarfile
from collections import Counter
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
ARCH = ROOT / "data" / "raw" / "psnpbind"
INTERIM = ROOT / "data" / "interim" / "psnpbind"
PROC = ROOT / "data" / "processed"

# Plausible range for a best-pose Vina score (kcal/mol). Positive or near-zero
# scores come from steric clashes / failed dockings and are not real binding.
VINA_MIN, VINA_MAX = -15.0, -1.0
DDG_MAX = 3.0   # |score_variant - score_WT| above this is treated as a clash artifact

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
    # protonation / force-field variants of the standard residues
    "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H", "HSE": "H", "HSP": "H",
    "CYX": "C", "CYM": "C", "ASH": "D", "GLH": "E", "LYN": "K",
}

LOG_RE = re.compile(r"^[^/]+/proteins/([^/]+)/vina/([^/]+)/[^/]+_min_log\.txt$")
PDB_RE = re.compile(r"^[^/]+/proteins/([^/]+)/[^/]+_final\.pdb$")
SCORE_RE = re.compile(r"^\s*1\s+(-?\d+\.\d+)", re.M)  # Vina table, mode 1 = best pose


def variant_of(folder):
    """'1owh_protein_Repair_20' -> '20', '1owh_protein_Repair_WT' -> 'WT'."""
    return folder.split("_Repair_")[-1]


def parse_ca(text):
    """{(chain, resnum, icode): one-letter residue} from the CA atoms."""
    res = {}
    for line in text.splitlines():
        if not line.startswith("ATOM") or line[12:16].strip() != "CA":
            continue
        if line[16] not in " A":          # keep first alternate location only
            continue
        try:
            key = (line[21], int(line[22:26]), line[26].strip())
        except ValueError:
            continue
        aa = THREE2ONE.get(line[17:20].strip().upper())
        if aa:
            res[key] = aa
    return res


def derive_mutations(residues):
    """Compare every variant to WT (or to the consensus if WT is missing)."""
    wt = residues.get("WT")
    if wt is None:
        print("  WARNING: no WT structure found, using consensus residues instead")
        votes = {}
        for r in residues.values():
            for k, aa in r.items():
                votes.setdefault(k, Counter())[aa] += 1
        wt = {k: c.most_common(1)[0][0] for k, c in votes.items()}
    rows = []
    for var, r in residues.items():
        if var == "WT":
            rows.append({"variant": var, "n_mutations": 0, "mutations": ""})
            continue
        diffs = sorted((k for k in r if k in wt and r[k] != wt[k]))
        muts = [f"{k[0].strip() or '_'}:{wt[k]}{k[1]}{k[2]}{r[k]}" for k in diffs]
        rows.append({"variant": var, "n_mutations": len(muts), "mutations": ";".join(muts)})
    return pd.DataFrame(rows)


def process_target(path):
    target = path.name.replace(".tar.gz", "")
    scores, residues = [], {}
    with tarfile.open(path, "r|gz") as tf:
        for m in tqdm(tf, desc=target, unit="files", mininterval=5):
            if not m.isfile():
                continue
            name = m.name[2:] if m.name.startswith("./") else m.name
            mm = LOG_RE.match(name)
            if mm:
                text = tf.extractfile(m).read().decode("utf-8", "ignore")
                s = SCORE_RE.search(text)
                if s:
                    scores.append((variant_of(mm.group(1)), mm.group(2), float(s.group(1))))
                continue
            mp = PDB_RE.match(name)
            if mp:
                text = tf.extractfile(m).read().decode("utf-8", "ignore")
                residues[variant_of(mp.group(1))] = parse_ca(text)

    sc = pd.DataFrame(scores, columns=["variant", "ligand", "vina_score"])
    sc = sc.drop_duplicates(["variant", "ligand"])
    var = derive_mutations(residues)

    INTERIM.mkdir(parents=True, exist_ok=True)
    for df, suffix in ((sc, "scores"), (var, "variants")):
        tmp = INTERIM / f"{target}_{suffix}.csv.tmp"
        df.to_csv(tmp, index=False)
        tmp.replace(INTERIM / f"{target}_{suffix}.csv")   # atomic: no half-written files

    print(f"  {target}: {len(sc)} scores, {sc['variant'].nunique()} variants, "
          f"{int((var['n_mutations'] == 1).sum())} single-point, "
          f"{int((var['n_mutations'] > 1).sum())} multi-point")


def merge_all():
    all_scores, all_pairs = [], []
    for sf in sorted(INTERIM.glob("*_scores.csv")):
        target = sf.name.replace("_scores.csv", "")
        vf = INTERIM / f"{target}_variants.csv"
        if not vf.exists():
            continue
        sc = pd.read_csv(sf, dtype={"variant": str})
        var = pd.read_csv(vf, dtype={"variant": str}).fillna({"mutations": ""})
        sc.insert(0, "target", target)
        all_scores.append(sc)

        wt = sc[sc["variant"] == "WT"][["ligand", "vina_score"]].rename(
            columns={"vina_score": "score_wt"})
        mt = sc[sc["variant"] != "WT"].rename(columns={"vina_score": "score_variant"})
        pairs = mt.merge(wt, on="ligand", how="inner").merge(var, on="variant", how="left")
        pairs["ddg_vina"] = (pairs["score_variant"] - pairs["score_wt"]).round(3)
        pairs["pair_ok"] = (
            pairs["score_variant"].between(VINA_MIN, VINA_MAX)
            & pairs["score_wt"].between(VINA_MIN, VINA_MAX)
            & (pairs["ddg_vina"].abs() <= DDG_MAX)
        )
        all_pairs.append(pairs)

    if not all_scores:
        print("No interim files found; run the parser first.")
        return
    PROC.mkdir(parents=True, exist_ok=True)
    scores = pd.concat(all_scores, ignore_index=True)
    scores["score_ok"] = scores["vina_score"].between(VINA_MIN, VINA_MAX)
    pairs = pd.concat(all_pairs, ignore_index=True)
    scores.to_csv(PROC / "psnpbind_scores.csv", index=False)
    pairs.to_csv(PROC / "psnpbind_ddg.csv", index=False)

    print("\n=== PSnpBind summary ===")
    print(f"targets parsed:                {scores['target'].nunique()}")
    print(f"docking scores (all variants): {len(scores)}")
    print(f"variant-vs-WT pairs:           {len(pairs)}")
    print(f"  single-point variants:       {int((pairs['n_mutations'] == 1).sum())}")
    print(f"  multi-point variants:        {int((pairs['n_mutations'] > 1).sum())}")
    bad_s = int((~scores["score_ok"]).sum())
    print(f"scores outside [{VINA_MIN}, {VINA_MAX}]:  {bad_s} ({bad_s / len(scores):.2%})")
    print(f"pairs failing filters:          {int((~pairs['pair_ok']).sum())} "
          f"({(~pairs['pair_ok']).mean():.2%})   kept: {int(pairs['pair_ok'].sum())}")
    ok_s, ok_p = scores[scores["score_ok"]], pairs[pairs["pair_ok"]]
    print("Vina score, valid only (kcal/mol):\n", ok_s["vina_score"].describe().round(2).to_string())
    print("ddg_vina, valid pairs only (kcal/mol):\n", ok_p["ddg_vina"].describe().round(2).to_string())
    print("valid pairs per target (top 5):", ok_p["target"].value_counts().head(5).to_dict())
    print(f"saved -> {PROC / 'psnpbind_scores.csv'}\n         {PROC / 'psnpbind_ddg.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", help="only these targets, e.g. 1owh 2c3i")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-parse even if interim files exist")
    args = ap.parse_args()

    if not args.merge_only:
        archives = sorted(ARCH.glob("*.tar.gz"))
        if args.targets:
            archives = [a for a in archives if a.name.replace(".tar.gz", "") in args.targets]
        for a in archives:
            target = a.name.replace(".tar.gz", "")
            done = (INTERIM / f"{target}_scores.csv").exists() and \
                   (INTERIM / f"{target}_variants.csv").exists()
            if done and not args.force:
                print(f"skip {target} (already parsed)")
                continue
            process_target(a)
    merge_all()


if __name__ == "__main__":
    main()