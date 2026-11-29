"""
Run: python src/training/baseline_gbm.py
Outputs: results/ddg_cv_predictions_gbm.csv, results/ddg_cv_predictions_rf.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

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


def make_models(wt_only=False):
    if wt_only:            # one feature: keep the models tiny
        return {
            "gbm": lambda: HistGradientBoostingRegressor(max_depth=2, learning_rate=0.05, max_iter=100,
                                                         min_samples_leaf=20, random_state=0),
            "lin": lambda: LinearRegression(),
        }
    return {
        "gbm": lambda: HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0,
            min_samples_leaf=15, random_state=0),
        "rf": lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=0),
    }


def main(folds="uniprot", wt_affinity=False, wt_pred=False, wt_only=False):
    """wt_affinity: + log10 of the measured wild-type constant   (suffix _wt)
       wt_pred:     + stage-1 predicted wild-type pAffinity       (suffix _wtpred)
       wt_only:     ONLY the measured wild-type constant          (suffix _wtonly)"""
    suffix = (("_wtonly" if wt_only else "_wt" if wt_affinity else "_wtpred" if wt_pred else "")
              + ("_hom" if folds == "homology" else ""))
    graphs = apply_folds(load_graphs(GRAPHS), folds)
    plat = pd.read_csv(ROOT / "data" / "processed" / "platinum_split.csv")
    rows_ = [int(g.row) for g in graphs]
    log_kwt = np.log10(plat.loc[rows_, "k_wt"].astype(float).to_numpy())
    names = NAMES
    X = np.array([describe(g) for g in graphs])
    if wt_only:
        X, names = log_kwt.reshape(-1, 1), ["log10_k_wt"]
    elif wt_affinity:
        X, names = np.c_[X, log_kwt], NAMES + ["log10_k_wt"]
    elif wt_pred:
        f = ROOT / "data" / "processed" / "platinum_wt_pred.csv"
        if not f.exists():
            raise SystemExit("run src/training/predict_wt_affinity.py first")
        pk = pd.read_csv(f).set_index("row").loc[rows_, "pred_pk_wt"].to_numpy()
        X, names = np.c_[X, pk], NAMES + ["pred_pk_wt"]
    y = np.array([float(g.y) for g in graphs])
    fold = np.array([int(g.cv_fold) for g in graphs])
    print(f"{len(graphs)} graphs, {X.shape[1]} features, folds {sorted(set(fold))}")

    if (wt_only or wt_affinity) and "k_mt" in plat:
        lk_mt = np.log10(plat.loc[rows_, "k_mt"].astype(float).to_numpy())
        print("label structure (ddG = RT ln(K_mut / K_wt) contains K_wt):")
        print(f"  corr(log10 K_wt, ddG)       = {np.corrcoef(log_kwt, y)[0, 1]:+.3f}")
        print(f"  corr(log10 K_wt, log10 K_mut) = {np.corrcoef(log_kwt, lk_mt)[0, 1]:+.3f}   "
              f"| spread (std of log10): K_wt {log_kwt.std():.2f}, K_mut {lk_mt.std():.2f}\n")

    for name, make in make_models(wt_only).items():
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

    if not wt_only:
        rf = make_models()["rf"]().fit(X, y)
        imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
        print("most informative descriptors (random forest, fitted on all data):")
        for n, val in imp.head(8).items():
            print(f"  {n:28s} {val:.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="uniprot", choices=["uniprot", "homology"])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--wt-affinity", action="store_true", help="+ log10 of the measured wild-type constant")
    g.add_argument("--wt-pred", action="store_true", help="+ predicted wild-type pAffinity (predict_wt_affinity.py)")
    g.add_argument("--wt-only", action="store_true", help="ONLY the measured wild-type constant (ablation)")
    a = ap.parse_args()
    main(a.folds, a.wt_affinity, a.wt_pred, a.wt_only)