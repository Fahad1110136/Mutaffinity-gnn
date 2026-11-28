"""
    python src/training/cv_suite.py --only gbm                    # seconds
    python src/training/cv_suite.py --only gnn_mut gnn_mut_pre    # GNN variants (10-15 min each)
    python src/training/cv_suite.py --table                       # just print the table

Variants
  gbm / rf      gradient boosting / random forest on graph descriptors (baseline_gbm.py)
  gnn_mut       GNN whose ddG head sees only the mutated residue (cannot memorise proteins)
  gnn_mut_reg   same, smaller and more regularised
  gnn_mut_pre   gnn_mut starting from the PDBbind pre-trained encoder

Every run writes results/ddg_cv_predictions_<run>.csv; the table is computed from those files,
so earlier runs (scratch, pretrained) are included automatically. Output also saved to
results/cv_suite_summary.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from training import baseline_gbm, train_ddg  # noqa: E402
from training.common import load_graphs  # noqa: E402

PRE = "results/checkpoints/pretrain_affinity.pt"
GNN_CONFIGS = {
    "gnn_mut": ["--readout", "mut", "--tag", "gnn_mut"],
    "gnn_mut_reg": ["--readout", "mut", "--hidden", "32", "--dropout", "0.3", "--wd", "1e-3",
                    "--lr", "5e-4", "--tag", "gnn_mut_reg"],
    "gnn_mut_pre": ["--readout", "mut", "--pretrained", PRE, "--tag", "gnn_mut_pre"],
}
ORDER = ["scratch", "pretrained", "gbm", "rf", "gnn_mut", "gnn_mut_reg", "gnn_mut_pre"]


def summarise(run):
    f = ROOT / "results" / f"ddg_cv_predictions_{run}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    rows = []
    for k, d in df.groupby("fold"):
        rest = df[df["fold"] != k]["y_true"].mean()
        rmse = float(np.sqrt(np.mean((d["y_true"] - d["y_pred"]) ** 2)))
        base = float(np.sqrt(np.mean((d["y_true"] - rest) ** 2)))
        r = d["y_true"].corr(d["y_pred"]) if d["y_pred"].std() > 1e-9 else np.nan
        rows.append((rmse, base, r, d["y_true"].corr(d["y_pred"], method="spearman")))
    a = np.array(rows, dtype=float)
    return {"run": run, "rmse": a[:, 0].mean(), "baseline_rmse": a[:, 1].mean(),
            "beats_baseline": f"{int((a[:, 0] < a[:, 1]).sum())}/{len(a)} folds",
            "pearson": np.nanmean(a[:, 2]), "pearson_sd": np.nanstd(a[:, 2], ddof=1),
            "spearman": np.nanmean(a[:, 3])}


def table():
    runs = [r for r in ORDER if (ROOT / "results" / f"ddg_cv_predictions_{r}.csv").exists()]
    rows = [summarise(r) for r in runs]
    df = pd.DataFrame([r for r in rows if r])
    if df.empty:
        print("no CV results found yet")
        return
    print("\n=== grouped 5-fold CV, all runs (same folds) ===")
    print(f"{'run':14s} {'RMSE':>6s} {'(mean-pred)':>11s} {'beats it':>10s} {'Pearson':>8s} {'+/-':>6s} {'Spearman':>9s}")
    for _, r in df.iterrows():
        print(f"{r['run']:14s} {r['rmse']:6.3f} {r['baseline_rmse']:11.3f} {r['beats_baseline']:>10s} "
              f"{r['pearson']:8.3f} {r['pearson_sd']:6.3f} {r['spearman']:9.3f}")
    out = ROOT / "results" / "cv_suite_summary.csv"
    df.to_csv(out, index=False)
    print(f"saved -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=["gbm"] + list(GNN_CONFIGS), default=None)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--table", action="store_true", help="only print the comparison table")
    a = ap.parse_args()
    if not a.table:
        todo = a.only if a.only is not None else ["gbm"] + list(GNN_CONFIGS)
        for name in todo:
            print(f"\n######## {name} ########", flush=True)
            if name == "gbm":
                baseline_gbm.main()
                continue
            args = train_ddg.parse_args(GNN_CONFIGS[name] + ["--cv", "--epochs", str(a.epochs),
                                                              "--patience", str(a.patience)])
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            train_ddg.run_cv(load_graphs(train_ddg.GRAPHS), args, args.tag)
    table()


if __name__ == "__main__":
    main()