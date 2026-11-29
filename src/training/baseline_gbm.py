"""
Run: python src/training/baseline_gbm.py
Outputs: results/ddg_cv_predictions_gbm.csv, results/ddg_cv_predictions_rf.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from training.common import apply_folds, load_graphs, metrics  # noqa: E402

GRAPHS = ROOT / "data" / "processed" / "graphs" / "platinum_graphs.pt"
AA = "ACDEFGHIKLMNPQRSTVWY"
RES_NAMES = ([f"wt_{a}" for a in AA] + ["wt_X", "rel_sasa", "ss_helix", "ss_strand", "ss_coil",
             "hydropathy", "volume", "charge", "aromatic", "polar", "dist_to_ligand", "is_mutated"]
             + [f"mt_{a}" for a in AA] + ["d_hydropathy", "d_volume", "d_charge"])
LIG_NAMES = ["lig_" + n for n in ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "other_elem", "degree",
             "charge", "aromatic", "in_ring", "n_H", "donor", "acceptor", "hydrophobic",
             "sp", "sp2", "sp3", "other_hyb"]]
GRAPH_NAMES = ["n_res", "n_atoms", "n_contacts", "n_hbond", "n_hydrophobic",
               "mut_n_contacts", "mut_min_contact_dist", "mut_degree"]
NAMES = ["mut_" + n for n in RES_NAMES] + LIG_NAMES + GRAPH_NAMES


def describe(d):
    """Fixed-length descriptor vector for one graph (mutated residue + ligand + pocket)."""
    x = d["residue"].x.numpy()
    flag = x[:, 31] > 0.5
    mut = x[flag].mean(0) if flag.any() else np.zeros(x.shape[1])
    ei = d["residue", "contacts", "atom"].edge_index.numpy()
    ea = d["residue", "contacts", "atom"].edge_attr.numpy()
    on_mut = flag[ei[0]] if ei.shape[1] else np.zeros(0, bool)
    rr = d["residue", "near", "residue"].edge_index.numpy()
    deg = flag[rr[0]].sum() / max(flag.sum(), 1) if rr.shape[1] else 0.0
    lig = d["atom"].x.numpy().mean(0)
    graph = [len(x), d["atom"].x.shape[0], ea.shape[0], ea[:, 1].sum(), ea[:, 3].sum(),
             on_mut.sum(), ea[on_mut, 0].min() if on_mut.any() else 1.0, deg]
    return np.concatenate([mut, lig, graph]).astype(np.float64)


def make_models():
    return {
        "gbm": lambda: HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0,
            min_samples_leaf=15, random_state=0),
        "rf": lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=0),
    }


def main(folds="uniprot", wt_affinity=False):
    suffix = ("_wt" if wt_affinity else "") + ("_hom" if folds == "homology" else "")
    graphs = apply_folds(load_graphs(GRAPHS), folds)
    names = NAMES
    X = np.array([describe(g) for g in graphs])
    if wt_affinity:        # wild-type affinity of the complex, a feature of mCSM-lig (unit-free: log10)
        k_wt = pd.read_csv(ROOT / "data" / "processed" / "platinum_split.csv")["k_wt"]
        X = np.c_[X, np.log10([float(k_wt.loc[int(g.row)]) for g in graphs])]
        names = NAMES + ["log10_k_wt"]
    y = np.array([float(g.y) for g in graphs])
    fold = np.array([int(g.cv_fold) for g in graphs])
    print(f"{len(graphs)} graphs, {X.shape[1]} descriptors, folds {sorted(set(fold))}")

    for name, make in make_models().items():
        rows, per = [], []
        for k in sorted(set(fold)):
            tr, te = fold != k, fold == k
            model = make().fit(X[tr], y[tr])
            p = model.predict(X[te])
            m = metrics(y[te], p)
            base = float(np.sqrt(np.mean((y[te] - y[tr].mean()) ** 2)))
            per.append({**m, "base": base})
            print(f"[{name}{suffix}] fold {k}: n={te.sum():3d}  RMSE {m['rmse']:.3f} (baseline {base:.3f})  "
                  f"Pearson {m['pearson']:.3f}  Spearman {m['spearman']:.3f}")
            for i, pp in zip(np.where(te)[0], p):
                g = graphs[i]
                rows.append({"fold": k, "row": g.row, "pdb_id": g.pdb_id, "mutation": g.mutation,
                             "group": g.group, "y_true": y[i], "y_pred": pp})
        pf = pd.DataFrame(per)
        print(f"=== {name}{suffix}: RMSE {pf['rmse'].mean():.3f} +/- {pf['rmse'].std():.3f} "
              f"(baseline {pf['base'].mean():.3f})  Pearson {pf['pearson'].mean():.3f} +/- "
              f"{pf['pearson'].std():.3f}  Spearman {pf['spearman'].mean():.3f}\n")
        out = ROOT / "results" / f"ddg_cv_predictions_{name}{suffix}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)

    rf = make_models()["rf"]().fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
    print("most informative descriptors (random forest, fitted on all data):")
    for n, v in imp.head(12).items():
        print(f"  {n:28s} {v:.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="uniprot", choices=["uniprot", "homology"])
    ap.add_argument("--wt-affinity", action="store_true", help="add log10 of the wild-type constant as a feature")
    a = ap.parse_args()
    main(a.folds, a.wt_affinity)