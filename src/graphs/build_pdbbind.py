"""
    python src/graphs/build_pdbbind.py --limit 200      # quick test
    python src/graphs/build_pdbbind.py                  # all pretrain_ok complexes

Uses every complex flagged `pretrain_ok` in data/processed/pdbbind_split.csv
(exact Kd/Ki, pAffinity 2-12, not used by Platinum). The ligand comes from the
PDBbind SDF (real bond orders); the protein is cropped to 16 A around it.
Complexes with a ligand over 80 heavy atoms (large peptides) are skipped.

Writes: data/processed/graphs/pdbbind_graphs.pt, pdbbind_graphs_index.csv
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from featurize import (Protein, build_graph_from_mol, load_sdf_ligand,  # noqa: E402
                       to_hetero)

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
COMPLEXES = ROOT / "data" / "raw" / "pdbbind" / "complexes" / "P-L"
OUT = PROC / "graphs"
MAX_LIG_ATOMS = 80
CROP = 16.0


def work(job):
    pid, folder = job
    try:
        mol, known, xyz = load_sdf_ligand(Path(folder) / f"{pid}_ligand.sdf")
        if mol is None:
            return pid, None, {"error": xyz}            # xyz carries the reason here
        if mol.GetNumAtoms() > MAX_LIG_ATOMS:
            return pid, None, {"error": "ligand_too_large"}
        prot = Protein(Path(folder) / f"{pid}_protein.pdb", center=xyz, crop=CROP)
        if len(prot.keys) < 10:
            return pid, None, {"error": "protein_too_small"}
        g, info = build_graph_from_mol(prot, mol, known, "sdf", xyz)
        return pid, g, info
    except Exception as e:                               # keep the pool alive
        return pid, None, {"error": f"exception:{type(e).__name__}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = ap.parse_args(argv)

    from tqdm import tqdm
    import torch

    labels = pd.read_csv(PROC / "pdbbind_split.csv")
    labels = labels[labels["pretrain_ok"]].reset_index(drop=True)
    if args.limit:
        labels = labels.head(args.limit)
    folders = {p.name.lower(): p for p in COMPLEXES.glob("*/*") if p.is_dir()}
    meta = labels.set_index("pdb_id")
    jobs = [(pid, str(folders[pid])) for pid in labels["pdb_id"] if pid in folders]
    print(f"{len(jobs)} complexes to build with {args.workers} worker(s)")

    graphs, index, fails = [], [], {}
    with Pool(args.workers) as pool:
        for pid, g, info in tqdm(pool.imap_unordered(work, jobs, chunksize=8),
                                 total=len(jobs), desc="pdbbind", unit="complex"):
            if g is None:
                fails[info["error"]] = fails.get(info["error"], 0) + 1
                continue
            m = meta.loc[pid]
            graphs.append(to_hetero(g, y=m["p_affinity"], pdb_id=pid, split=str(m["split"]),
                                    affinity_type=str(m["affinity_type"]),
                                    bond_orders_known=bool(info["bond_orders_known"])))
            index.append({"graph": len(graphs) - 1, "pdb_id": pid, "p_affinity": m["p_affinity"],
                          "split": m["split"], **info})

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, OUT / "pdbbind_graphs.pt")
    idx = pd.DataFrame(index)
    idx.to_csv(OUT / "pdbbind_graphs_index.csv", index=False)

    print("\n=== PDBbind graphs ===")
    print(f"built {len(graphs)} / {len(jobs)}   failures: {fails or 'none'}")
    print("bond orders known:", f"{idx['bond_orders_known'].mean():.0%}")
    for c in ("n_res", "n_atoms", "n_contacts"):
        print(f"{c:10s} median {idx[c].median():.0f}  90th pct {idx[c].quantile(0.9):.0f}  max {idx[c].max()}")
    print("pAffinity: mean %.2f  std %.2f" % (idx["p_affinity"].mean(), idx["p_affinity"].std()))
    print("split:", idx["split"].value_counts().to_dict())
    print(f"saved -> {OUT / 'pdbbind_graphs.pt'}")


if __name__ == "__main__":
    main()