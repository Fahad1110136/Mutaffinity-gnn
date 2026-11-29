"""
Run:
python src/data/make_homology_folds.py                  # default threshold 0.25
python src/data/make_homology_folds.py --threshold 0.35
Output: data/processed/platinum_folds.csv 
Use with: train_ddg.py --cv --folds homology  /  cv_suite.py --folds homology
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
STRUCT = ROOT / "data" / "raw" / "platinum" / "structures"
AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
       "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
       "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}


def sequence_of(pdb_id):
    """Sequence of the longest protein chain (from the CA atoms of the first model)."""
    chains, seen = defaultdict(list), set()
    for line in (STRUCT / f"{pdb_id.upper()}.pdb").read_text(errors="ignore").splitlines():
        if line.startswith("ENDMDL"):
            break
        if line[:6] != "ATOM  " or line[12:16].strip() != "CA" or line[16] not in " A":
            continue
        key = (line[21], line[22:27])
        if key not in seen:
            seen.add(key)
            chains[line[21]].append(AA3.get(line[17:20].strip(), "X"))
    return "".join(max(chains.values(), key=len)) if chains else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    plat = pd.read_csv(PROC / "platinum_split.csv")
    qc = pd.read_csv(PROC / "platinum_structure_qc.csv")
    qc = qc[(qc["res_status"] == "ok") & (qc["ligand_status"] != "ligand_missing")].copy()
    qc["graph_pdb"] = qc["graph_pdb"].astype(str).str.upper()
    qc["seq"] = [sequence_of(p) for p in qc["graph_pdb"]]
    qc = qc[qc["seq"].str.len() > 0].reset_index(drop=True)

    uniq = sorted(set(qc["seq"]))
    print(f"{len(qc)} rows, {qc['graph_pdb'].nunique()} structures, {len(uniq)} unique sequences")
    al = PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score, al.mode = -10, -0.5, "global"
    al.end_gap_score = 0                                   # constructs of different length
    self_score = [al.score(s, s) for s in uniq]
    src, dst = [], []
    for i in tqdm(range(len(uniq)), desc="aligning", unit="seq"):
        for j in range(i + 1, len(uniq)):
            if al.score(uniq[i], uniq[j]) / min(self_score[i], self_score[j]) >= args.threshold:
                src.append(i)
                dst.append(j)
    n = len(uniq)
    _, lab = connected_components(coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)), directed=False)
    qc["cluster"] = qc["seq"].map(dict(zip(uniq, lab)))

    # spread whole clusters over folds, largest first, always into the emptiest fold
    sizes = qc["cluster"].value_counts()
    k = min(args.folds, len(sizes))
    fold_of, load = {}, np.zeros(k)
    for c, s in sizes.items():
        f = int(load.argmin())
        fold_of[c] = f
        load[f] += s
    qc["fold_homology"] = qc["cluster"].map(fold_of)
    qc["group"] = plat.loc[qc["row"], "group"].to_numpy()
    qc["protein"] = plat.loc[qc["row"], "protein"].to_numpy()
    qc[["row", "graph_pdb", "cluster", "fold_homology", "group"]].to_csv(PROC / "platinum_folds.csv", index=False)

    print(f"\nthreshold {args.threshold}: {len(sizes)} clusters; fold sizes {load.astype(int).tolist()}")
    if k < args.folds:
        print(f"WARNING: only {len(sizes)} clusters, using {k} folds")
    print("largest clusters (rows | UniProt ids | example protein name):")
    for c, s in sizes.head(6).items():
        d = qc[qc["cluster"] == c]
        print(f"  cluster {c:3d}: {s:3d} rows | {d['group'].nunique():2d} UniProt ids | {d['protein'].iloc[0][:45]}")
    multi = qc.groupby("cluster")["group"].transform("nunique") > 1
    print(f"\nrows whose cluster spans more than one UniProt id: {int(multi.sum())} / {len(qc)} "
          f"({multi.mean():.0%})  <- these were leaking under UniProt grouping")
    cross = qc.groupby("group")["cluster"].nunique()
    print(f"UniProt ids split across several clusters (e.g. multi-domain/odd chains): {int((cross > 1).sum())}")
    print(f"saved -> {PROC / 'platinum_folds.csv'}")


if __name__ == "__main__":
    main()