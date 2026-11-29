"""
Run: python src/training/predict_wt_affinity.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models.mutaffinity import MUT_FLAG_COL, MUT_SLICE, MutAffinityGNN  # noqa: E402
from training.common import load_graphs  # noqa: E402

GRAPHS = ROOT / "data" / "processed" / "graphs" / "platinum_graphs.pt"
CKPT = ROOT / "results" / "checkpoints" / "pretrain_affinity.pt"


def wild_type_view(g):
    """Same complex with the mutation switched off."""
    d = g.clone()
    x = d["residue"].x.clone()
    x[:, MUT_FLAG_COL] = 0.0
    x[:, MUT_SLICE] = 0.0
    d["residue"].x = x
    d["residue"].mut_mask = torch.zeros(x.shape[0], dtype=torch.bool)
    return d


def main():
    ck = torch.load(CKPT, weights_only=False)
    a = ck["args"]
    model = MutAffinityGNN(hidden=a["hidden"], layers=a["layers"], dropout=0.0)
    model.load_state_dict(ck["state"])
    model.eval()
    graphs = load_graphs(GRAPHS)
    views = [wild_type_view(g) for g in graphs]
    pred = []
    with torch.no_grad():
        for i in range(0, len(views), 128):
            b = Batch.from_data_list(views[i:i + 128])
            pred.append(model(b, task="affinity").numpy() * ck["y_std"] + ck["y_mean"])
    pred = np.concatenate(pred)

    plat = pd.read_csv(ROOT / "data" / "processed" / "platinum_split.csv")
    rows = [int(g.row) for g in graphs]
    exp = 9.0 - np.log10(plat.loc[rows, "k_wt"].astype(float).to_numpy())     # K_wt in nM -> pK
    out = pd.DataFrame({"row": rows, "pred_pk_wt": pred, "exp_pk_wt": exp})
    out.to_csv(ROOT / "data" / "processed" / "platinum_wt_pred.csv", index=False)

    print(f"{len(out)} complexes | predicted pK: mean {pred.mean():.2f} sd {pred.std():.2f} | "
          f"measured pK: mean {exp.mean():.2f} sd {exp.std():.2f}")
    print(f"stage-1 skill on Platinum wild-type affinity: Pearson {pearsonr(pred, exp)[0]:.3f}, "
          f"Spearman {spearmanr(pred, exp)[0]:.3f}, RMSE {np.sqrt(np.mean((pred - exp) ** 2)):.2f} pK units")
    print(f"saved -> {ROOT / 'data' / 'processed' / 'platinum_wt_pred.csv'}")


if __name__ == "__main__":
    main()