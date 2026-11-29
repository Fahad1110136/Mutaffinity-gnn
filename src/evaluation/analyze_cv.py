"""
Run: python src/evaluation/analyze_cv.py
Outputs: results/evaluation_summary.csv, results/figures/cv_evaluation.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
BASE_RUNS = ["scratch", "pretrained", "gbm", "rf", "gbm_wt", "rf_wt", "gnn_mut", "gnn_mut_reg", "gnn_mut_pre"]
BASE_ENSEMBLE = ["gbm", "rf", "gnn_mut", "gnn_mut_reg"]
RUNS, ENSEMBLE, SUFFIX = BASE_RUNS, BASE_ENSEMBLE, ""
N_BOOT = 500


def load(run):
    f = RES / f"ddg_cv_predictions_{run}.csv"
    return pd.read_csv(f) if f.exists() else None


def within_pearson(g, y, p, min_n=5):
    """Pearson after removing each protein's mean (true and predicted)."""
    df = pd.DataFrame({"g": g, "y": y, "p": p})
    df = df.groupby("g").filter(lambda d: len(d) >= min_n)
    if len(df) < 10:
        return np.nan
    yc = df["y"] - df.groupby("g")["y"].transform("mean")
    pc = df["p"] - df.groupby("g")["p"].transform("mean")
    return pearsonr(yc, pc)[0] if pc.std() > 1e-9 else np.nan


def auroc(y, p, t):
    lab = np.asarray(y) > t
    return roc_auc_score(lab, p) if 0 < lab.sum() < len(lab) else np.nan


def stats(df):
    y, p, g = df["y_true"].to_numpy(), df["y_pred"].to_numpy(), df["group"].to_numpy()
    return {
        "pearson": pearsonr(y, p)[0] if p.std() > 1e-9 else np.nan,
        "spearman": spearmanr(y, p)[0],
        "within_pearson": within_pearson(g, y, p),
        "auroc_0.5": auroc(y, p, 0.5),
        "auroc_1.0": auroc(y, p, 1.0),
    }


def bootstrap_ci(df, keys, seed=0):
    """95% CI of each statistic, resampling whole proteins."""
    rng = np.random.default_rng(seed)
    by = {g: d.reset_index(drop=True) for g, d in df.groupby("group")}
    names, out = list(by), {k: [] for k in keys}
    for _ in range(N_BOOT):
        pick = rng.choice(names, size=len(names), replace=True)
        s = stats(pd.concat([by[g] for g in pick], ignore_index=True))
        for k in keys:
            out[k].append(s[k])
    return {k: tuple(np.nanpercentile(v, [2.5, 97.5])) for k, v in out.items()}


def main():
    global RUNS, ENSEMBLE, SUFFIX
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="uniprot", choices=["uniprot", "homology"])
    if ap.parse_args().folds == "homology":
        SUFFIX = "_hom"
        RUNS, ENSEMBLE = [r + SUFFIX for r in BASE_RUNS], [r + SUFFIX for r in BASE_ENSEMBLE]
        print("evaluating the HOMOLOGY-fold runs (stricter)")
    runs = {r: load(r) for r in RUNS}
    runs = {r: d for r, d in runs.items() if d is not None}
    parts = [runs[r] for r in ENSEMBLE if r in runs]
    if len(parts) >= 2:
        allp = pd.concat(parts)
        ens = allp.groupby("row").agg(y_true=("y_true", "first"), group=("group", "first"),
                                      fold=("fold", "first"), y_pred=("y_pred", "mean")).reset_index()
        runs["ensemble"] = ens
        print(f"ensemble = equal-weight mean of: {[r for r in ENSEMBLE if r in runs]}")

    base = next(iter(runs.values()))
    print(f"\n{len(base)} mutations, {base['group'].nunique()} proteins | "
          f"destabilising (ddG>0.5): {(base['y_true'] > 0.5).mean():.0%}, "
          f"(ddG>1.0): {(base['y_true'] > 1.0).mean():.0%}\n")

    keys = ["pearson", "within_pearson", "auroc_0.5", "auroc_1.0"]
    rows = []
    print(f"{'run':12s} {'Pearson [95% CI]':>22s} {'within-protein r':>18s} {'AUROC>0.5':>10s} {'AUROC>1.0 [95% CI]':>24s}")
    for name, df in runs.items():
        s, ci = stats(df), bootstrap_ci(df, keys)
        rows.append({"run": name, **s, **{f"{k}_lo": ci[k][0] for k in keys},
                     **{f"{k}_hi": ci[k][1] for k in keys}})
        print(f"{name:12s} {s['pearson']:7.3f} [{ci['pearson'][0]:5.2f},{ci['pearson'][1]:5.2f}]"
              f" {s['within_pearson']:9.3f} [{ci['within_pearson'][0]:5.2f},{ci['within_pearson'][1]:5.2f}]"
              f" {s['auroc_0.5']:8.3f} {s['auroc_1.0']:9.3f} [{ci['auroc_1.0'][0]:5.2f},{ci['auroc_1.0'][1]:5.2f}]")
    pd.DataFrame(rows).to_csv(RES / f"evaluation_summary{SUFFIX}.csv", index=False)
    print("\nAUROC 0.5 = chance. Pooled Pearson mixes protein-level offsets with mutation effects;"
          " within-protein r removes them.")

    # figure: predicted vs experimental, and ROC for resistance-like (ddG > 1) mutations
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best = "ensemble" if "ensemble" in runs else next(iter(runs))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    d = runs[best]
    ax[0].scatter(d["y_true"], d["y_pred"], s=10, alpha=0.5)
    lim = [min(d["y_true"].min(), d["y_pred"].min()), max(d["y_true"].max(), d["y_pred"].max())]
    ax[0].plot(lim, lim, "k--", lw=0.8)
    ax[0].set_xlabel("experimental ddG (kcal/mol)")
    ax[0].set_ylabel("predicted ddG (kcal/mol), out-of-fold")
    ax[0].set_title(f"{best}: Pearson {stats(d)['pearson']:.2f}, unseen proteins")
    for name in [r for r in ("gbm" + SUFFIX, "gnn_mut" + SUFFIX, "gnn_mut_reg" + SUFFIX, "ensemble") if r in runs]:
        dd = runs[name]
        if 0 < (dd["y_true"] > 1).sum() < len(dd):
            fpr, tpr, _ = roc_curve(dd["y_true"] > 1.0, dd["y_pred"])
            ax[1].plot(fpr, tpr, label=f"{name} (AUROC {auroc(dd['y_true'], dd['y_pred'], 1.0):.2f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].set_xlabel("false positive rate")
    ax[1].set_ylabel("true positive rate")
    ax[1].set_title("flagging destabilising mutations (ddG > 1 kcal/mol)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    out = RES / "figures" / f"cv_evaluation{SUFFIX}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved -> {RES / ('evaluation_summary' + SUFFIX + '.csv')}\n         {out}")


if __name__ == "__main__":
    main()