import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr


def load_graphs(path):
    graphs = torch.load(path, weights_only=False)
    for g in graphs:                       # mut_index gets wrong offsets when batched; unused
        if "mut_index" in g:
            del g.mut_index
    return graphs


def apply_folds(graphs, mode):
    """mode 'homology': override cv_fold / group with the sequence-homology clusters
    (data/processed/platinum_folds.csv, from make_homology_folds.py). Returns the kept graphs."""
    if mode != "homology":
        return graphs
    import pandas as pd
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "data" / "processed" / "platinum_folds.csv"
    if not f.exists():
        raise SystemExit("run src/data/make_homology_folds.py first")
    df = pd.read_csv(f).set_index("row")
    keep = []
    for g in graphs:
        r = int(g.row)
        if r in df.index:
            g.cv_fold = int(df.loc[r, "fold_homology"])
            g.group = f"C{int(df.loc[r, 'cluster'])}"
            keep.append(g)
    print(f"homology folds: kept {len(keep)}/{len(graphs)} graphs in "
          f"{len({g.group for g in keep})} clusters")
    return keep


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = np.sum((y - y.mean()) ** 2)
    out = {"rmse": float(np.sqrt(np.mean((y - p) ** 2))), "mae": float(np.mean(np.abs(y - p))),
           "r2": float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan")}
    if len(y) > 2 and np.std(p) > 1e-9:
        out["pearson"] = float(pearsonr(y, p)[0])
        out["spearman"] = float(spearmanr(y, p)[0])
    else:
        out["pearson"] = out["spearman"] = float("nan")
    return out


@torch.no_grad()
def predict(model, loader, y_mean, y_std, task="ddg"):
    model.eval()
    ys, ps = [], []
    for b in loader:
        ps.append(model(b, task=task).numpy() * y_std + y_mean)
        ys.append(b.y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def fmt(m):
    return " ".join(f"{k} {v:.3f}" for k, v in m.items())