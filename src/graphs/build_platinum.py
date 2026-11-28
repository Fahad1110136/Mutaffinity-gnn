"""
    python src/graphs/build_platinum.py --example 2IEN --plot   # one complex + figure
    python src/graphs/build_platinum.py                         # all rows

Reads : data/processed/platinum_split.csv, platinum_structure_qc.csv
Writes: data/processed/graphs/platinum_graphs.pt   (list of PyG HeteroData)
        data/processed/graphs/platinum_graphs_index.csv
        results/figures/example_<pdb>_<mutation>.png   (with --plot)

Load later with:  graphs = torch.load(path, weights_only=False)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from featurize import (ATOM_DIM, BOND_DIM, CONTACT_DIM, RES_DIM, RR_DIM,  # noqa: E402
                       Protein, build_graph, to_hetero)

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
STRUCT = ROOT / "data" / "raw" / "platinum" / "structures"
OUT = PROC / "graphs"
FIG = ROOT / "results" / "figures"
DIST_COL = 30   # column of the "distance to ligand" feature in residue features


def build_row(plat, q, cache):
    r = plat.loc[int(q["row"])]
    pid = str(q["graph_pdb"]).upper()
    if pid not in cache:
        cache[pid] = Protein(STRUCT / f"{pid}.pdb")
    mut = dict(chain=r["chain"], resnum=int(r["resnum"]), wt_aa=r["wt_aa"], mt_aa=r["mt_aa"])
    g, info = build_graph(cache[pid], str(r["ligand_id"]), r["smiles"], mut)
    return r, pid, g, info


def plot(g, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(projection="3d")
    rp, ap = g["res_pos"], g["atom_pos"]
    sc = ax.scatter(*rp.T, c=g["res_x"][:, DIST_COL] * 10, cmap="viridis_r", s=28,
                    label="pocket residues (CA)")
    ax.scatter(*ap.T, c="tab:red", s=40, label="ligand atoms")
    for i, j in g["bond_index"].T:
        if i < j:
            ax.plot(*zip(ap[i], ap[j]), c="tab:red", lw=1.2)
    for r, a in g["contact_index"].T:
        ax.plot(*zip(rp[r], ap[a]), c="gray", lw=0.4, alpha=0.5)
    m = g["mut_nodes"]
    ax.scatter(*rp[m].T, marker="*", s=320, c="gold", edgecolors="k", label="mutated residue")
    fig.colorbar(sc, ax=ax, shrink=0.55, label="distance to ligand (A)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"figure saved -> {path}")


def example(plat, rows, pdb, do_plot):
    cand = rows[rows["graph_pdb"].str.upper() == pdb.upper()]
    if cand.empty:
        sys.exit(f"No usable row with structure {pdb}")
    q = cand.iloc[0]
    r, pid, g, info = build_row(plat, q, {})
    if g is None:
        sys.exit(f"Failed: {info}")
    print(f"=== example: {pid} {r['mutation']} chain {r['chain']} ligand {r['ligand_id']} "
          f"(structure role: {q['graph_role']}) ===")
    print(f"ddG = {r['ddg']:.2f} kcal/mol")
    for k, v in info.items():
        print(f"  {k:20s} {v}")
    print("\ngraph tensors:")
    for k, v in g.items():
        print(f"  {k:14s} {str(v.shape):12s} {v.dtype}")
    print(f"\nexpected dims: residue {RES_DIM}, atom {ATOM_DIM}, bond {BOND_DIM}, "
          f"contact {CONTACT_DIM}, near-edge {RR_DIM}")
    print("residue features finite:", bool(np.isfinite(g["res_x"]).all()),
          "| atom features finite:", bool(np.isfinite(g["atom_x"]).all()))
    if do_plot:
        plot(g, f"{pid} {r['mutation']}  ({r['ligand_id']})", FIG / f"example_{pid}_{r['mutation']}.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--example", metavar="PDB", help="build a single complex, e.g. 2IEN")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N rows (quick test)")
    args = ap.parse_args(argv)

    plat = pd.read_csv(PROC / "platinum_split.csv")
    qc = pd.read_csv(PROC / "platinum_structure_qc.csv")
    rows = qc[(qc["res_status"] == "ok") & (qc["ligand_status"] != "ligand_missing")]
    rows = rows.reset_index(drop=True)
    rows = rows.merge(plat[["ddg"]], left_on="row", right_index=True, how="left")

    if args.example:
        return example(plat, rows, args.example, args.plot)

    import torch
    from tqdm import tqdm
    if args.limit:
        rows = rows.head(args.limit)
    graphs, index, fails, cache = [], [], {}, {}
    for _, q in tqdm(rows.iterrows(), total=len(rows), desc="graphs", unit="complex"):
        r, pid, g, info = build_row(plat, q, cache)
        if g is None:
            fails[info["error"]] = fails.get(info["error"], 0) + 1
            continue
        graphs.append(to_hetero(
            g, y=r["ddg"], row=int(q["row"]), pdb_id=pid, mutation=r["mutation"],
            ligand_id=str(r["ligand_id"]), group=str(r["group"]), role=q["graph_role"],
            random_split=r["random_split"], grouped_split=r["grouped_split"],
            cv_fold=int(r["cv_fold"]), bond_orders_known=bool(info["bond_orders_known"])))
        index.append({"graph": len(graphs) - 1, "row": int(q["row"]), "pdb_id": pid,
                      "mutation": r["mutation"], "ligand_id": r["ligand_id"], "ddg": r["ddg"],
                      "group": r["group"], "random_split": r["random_split"],
                      "grouped_split": r["grouped_split"], "cv_fold": int(r["cv_fold"]),
                      "role": q["graph_role"], **info})
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, OUT / "platinum_graphs.pt")
    idx = pd.DataFrame(index)
    idx.to_csv(OUT / "platinum_graphs_index.csv", index=False)

    print(f"=== Platinum graphs ===")
    print(f"built {len(graphs)} / {len(rows)} graphs   failures: {fails or 'none'}")
    print("ligand bonds:", idx["ligand_bonds"].value_counts().to_dict())
    print(f"mutated residue inside the {8:.0f} A pocket: {idx['mut_in_pocket'].mean():.0%}")
    print("mutation copies flagged (homo-oligomers):", idx["n_mutated_nodes"].value_counts().to_dict())
    print(f"mutation connected to the ligand through the graph: {idx['mut_connected'].mean():.0%}"
          f"   | graphs with >1 component: {(idx['n_components'] > 1).mean():.0%}")
    far = idx[~idx["mut_in_pocket"]]
    if len(far):
        print(f"mutations outside the pocket: {len(far)}  (median distance to ligand "
              f"{far['mut_dist_to_ligand'].median():.1f} A, connected: {far['mut_connected'].mean():.0%})")
    for c in ("n_res", "n_atoms", "n_contacts", "n_hbond"):
        print(f"{c:11s} median {idx[c].median():.0f}  90th pct {idx[c].quantile(0.9):.0f}  max {idx[c].max()}")
    print("grouped split:", idx["grouped_split"].value_counts().to_dict())
    print(f"saved -> {OUT / 'platinum_graphs.pt'}\n         {OUT / 'platinum_graphs_index.csv'}")


if __name__ == "__main__":
    main()