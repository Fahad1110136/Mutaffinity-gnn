"""Shared helpers for the training scripts."""
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr


def load_graphs(path):
    graphs = torch.load(path, weights_only=False)
    for g in graphs:                       # mut_index gets wrong offsets when batched; unused
        if "mut_index" in g:
            del g.mut_index
    return graphs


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