"""
    python src/training/pretrain.py --max-graphs 500 --epochs 3   # quick test
    python src/training/pretrain.py                               # full run

Output: results/checkpoints/pretrain_affinity.pt (used by train_ddg.py --pretrained)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models.mutaffinity import MutAffinityGNN  # noqa: E402
from training.common import fmt, load_graphs, metrics, predict  # noqa: E402

GRAPHS = ROOT / "data" / "processed" / "graphs" / "pdbbind_graphs.pt"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--max-graphs", type=int)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    graphs = load_graphs(GRAPHS)
    if args.max_graphs:
        graphs = graphs[:args.max_graphs]
    train = [g for g in graphs if g.split == "train"]
    val = [g for g in graphs if g.split == "val"]
    print(f"loaded {len(graphs)} graphs: train {len(train)}, val {len(val)}")

    y_tr = np.array([float(g.y) for g in train])
    y_mean, y_std = float(y_tr.mean()), float(y_tr.std())
    y_val = np.array([float(g.y) for g in val])
    print(f"baseline (train mean) on val: RMSE {np.sqrt(np.mean((y_val - y_mean) ** 2)):.3f} pAffinity units")

    tl = DataLoader(train, batch_size=args.batch, shuffle=True)
    vl = DataLoader(val, batch_size=256)
    model = MutAffinityGNN(hidden=args.hidden, layers=args.layers, dropout=args.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.HuberLoss(delta=1.0)

    ckpt = ROOT / "results" / "checkpoints" / "pretrain_affinity.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    best, bad, t0 = float("inf"), 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for b in tl:
            opt.zero_grad()
            loss = loss_fn(model(b, task="affinity"), (b.y - y_mean) / y_std)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * b.num_graphs
        yv, pv = predict(model, vl, y_mean, y_std, task="affinity")
        mv = metrics(yv, pv)
        sched.step(mv["rmse"])
        improved = mv["rmse"] < best - 1e-4
        if improved:
            best, bad = mv["rmse"], 0
            torch.save({"state": model.state_dict(), "y_mean": y_mean, "y_std": y_std,
                        "args": vars(args)}, ckpt)
        else:
            bad += 1
        print(f"epoch {ep:3d}  train loss {tot / len(train):.4f}  val RMSE {mv['rmse']:.3f}  "
              f"val Pearson {mv['pearson']:.3f}  {'*' if improved else ' '} ({time.time() - t0:.0f}s)")
        if bad >= args.patience:
            print(f"early stop at epoch {ep}")
            break

    model.load_state_dict(torch.load(ckpt, weights_only=False)["state"])
    print("\n=== best pre-training checkpoint ===")
    print("val", fmt(metrics(*predict(model, vl, y_mean, y_std, task="affinity"))))
    print(f"saved -> {ckpt}")


if __name__ == "__main__":
    main()