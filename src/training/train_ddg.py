"""
Run:
python src/training/train_ddg.py --overfit 10                 # sanity check
python src/training/train_ddg.py                              # one grouped split
python src/training/train_ddg.py --cv                         # 5-fold grouped CV (stable numbers)
python src/training/train_ddg.py --cv --pretrained results/checkpoints/pretrain_affinity.pt
Outputs: 
results/checkpoints/ddg_<tag>_<split>.pt, results/ddg_predictions_<tag>_<split>.csv, results/ddg_cv_predictions_<tag>.csv
"""

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models.mutaffinity import MutAffinityGNN  # noqa: E402
from training.common import apply_folds, fmt, load_graphs, metrics, predict  # noqa: E402

GRAPHS = ROOT / "data" / "processed" / "graphs" / "platinum_graphs.pt"


def build_model(args):
    model = MutAffinityGNN(hidden=args.hidden, layers=args.layers, dropout=args.dropout,
                           readout=args.readout)
    if args.pretrained:
        state = torch.load(args.pretrained, weights_only=False)["state"]
        keep = {k: v for k, v in state.items() if not k.startswith("head.")}   # fresh ddG head
        missing, unexpected = model.load_state_dict(keep, strict=False)
        print(f"loaded pre-trained encoder ({len(keep)} tensors; "
              f"fresh: {sorted({k.split('.')[0] for k in missing})})")
    return model


def fit(train, val, args, verbose=True):
    """Train with early stopping on validation RMSE. Returns (model, y_mean, y_std)."""
    y_tr = np.array([float(g.y) for g in train])
    y_mean, y_std = float(y_tr.mean()), float(y_tr.std())
    tl = DataLoader(train, batch_size=args.batch, shuffle=True)
    vl = DataLoader(val, batch_size=128)
    model = build_model(args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    loss_fn = nn.HuberLoss(delta=2.0 / y_std)       # robust to the few extreme ddG values
    best, best_state, bad, t0 = float("inf"), None, 0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for b in tl:
            opt.zero_grad()
            loss = loss_fn(model(b), (b.y - y_mean) / y_std)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * b.num_graphs
        mv = metrics(*predict(model, vl, y_mean, y_std))
        sched.step(mv["rmse"])
        if mv["rmse"] < best - 1e-4:
            best, bad = mv["rmse"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"epoch {ep:3d}  train loss {tot / len(train):.4f}  val RMSE {mv['rmse']:.3f}  "
                  f"val Pearson {mv['pearson']:.3f}  ({time.time() - t0:.0f}s)")
        if bad >= args.patience:
            if verbose:
                print(f"early stop at epoch {ep}")
            break
    model.load_state_dict(best_state)
    return model, y_mean, y_std


def run_cv(graphs, args, tag):
    folds = sorted({int(g.cv_fold) for g in graphs})
    rows, per_fold = [], []
    for i, k in enumerate(folds):
        val_k = folds[(i + 1) % len(folds)]
        test = [g for g in graphs if int(g.cv_fold) == k]
        val = [g for g in graphs if int(g.cv_fold) == val_k]
        train = [g for g in graphs if int(g.cv_fold) not in (k, val_k)]
        model, ym, ys = fit(train, val, args, verbose=False)
        yt, yp = predict(model, DataLoader(test, batch_size=128), ym, ys)
        m = metrics(yt, yp)
        base = float(np.sqrt(np.mean((yt - ym) ** 2)))
        per_fold.append({**m, "baseline_rmse": base})
        print(f"fold {k}: n={len(test):3d}  RMSE {m['rmse']:.3f} (baseline {base:.3f})  "
              f"Pearson {m['pearson']:.3f}  Spearman {m['spearman']:.3f}", flush=True)
        for g, a, p in zip(test, yt, yp):
            rows.append({"fold": k, "row": g.row, "pdb_id": g.pdb_id, "mutation": g.mutation,
                         "group": g.group, "y_true": a, "y_pred": p})
    df = pd.DataFrame(rows)
    pooled = metrics(df["y_true"], df["y_pred"])
    pf = pd.DataFrame(per_fold)
    print(f"\n=== {len(folds)}-fold grouped CV [{tag}] ===")
    print(f"mean over folds: RMSE {pf['rmse'].mean():.3f} +/- {pf['rmse'].std():.3f}  "
          f"(baseline {pf['baseline_rmse'].mean():.3f})  "
          f"Pearson {pf['pearson'].mean():.3f} +/- {pf['pearson'].std():.3f}  "
          f"Spearman {pf['spearman'].mean():.3f}")
    print("pooled predictions:", fmt(pooled))
    out = ROOT / "results" / f"ddg_cv_predictions_{tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved -> {out}")
    return {"run": tag, "rmse": pf["rmse"].mean(), "baseline_rmse": pf["baseline_rmse"].mean(),
            "pearson": pf["pearson"].mean(), "pearson_sd": pf["pearson"].std(),
            "spearman": pf["spearman"].mean()}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", default="full", choices=["full", "mut"],
                    help="ddG head input: pocket+ligand+mutation (full) or mutation-centred only")
    ap.add_argument("--split", default="grouped_split", choices=["grouped_split", "random_split"])
    ap.add_argument("--cv", action="store_true", help="5-fold grouped cross-validation")
    ap.add_argument("--folds", default="uniprot", choices=["uniprot", "homology"],
                    help="CV folds: grouped by UniProt id, or by sequence-homology cluster (stricter)")
    ap.add_argument("--final", action="store_true",
                    help="train on all graphs (10%% random val for early stopping); checkpoint for explanations")
    ap.add_argument("--exclude-group", nargs="+", help="with --final: hold these protein group ids out entirely")
    ap.add_argument("--exclude-protein", help="with --final: hold out every protein whose name matches this "
                                              "regex (case-insensitive), e.g. protease")
    ap.add_argument("--pretrained", help="checkpoint from pretrain.py")
    ap.add_argument("--tag", help="name for output files (default: scratch / pretrained)")
    ap.add_argument("--overfit", type=int, default=0, help="train on the first N graphs only")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    args.tag = args.tag or (("pretrained" if args.pretrained else "scratch")
                            + ("_mut" if args.readout == "mut" else ""))
    if args.folds == "homology" and not args.tag.endswith("_hom"):
        args.tag += "_hom"
    return args


def main(argv=None):
    args = parse_args(argv)
    tag = args.tag

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    graphs = apply_folds(load_graphs(GRAPHS), args.folds if args.cv else "uniprot")
    print(f"loaded {len(graphs)} graphs | run: {tag}")

    # ---------------------------------------------------------------- overfit sanity check
    if args.overfit:
        sub = graphs[:args.overfit]
        y = np.array([float(g.y) for g in sub])
        y_mean, y_std = float(y.mean()), float(y.std() + 1e-6)
        model = MutAffinityGNN(hidden=args.hidden, layers=args.layers, dropout=0.0,
                               readout=args.readout)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        loader = DataLoader(sub, batch_size=len(sub), shuffle=False)
        batch = next(iter(loader))
        target = (batch.y - y_mean) / y_std
        print(f"overfit test on {len(sub)} graphs | baseline (predict the mean) RMSE: {y.std():.3f}")
        for ep in range(1, 401):
            model.train()
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(batch), target)
            loss.backward()
            opt.step()
            if ep % 50 == 0 or ep == 1:
                print(f"epoch {ep:3d}  loss {loss.item():.4f}  "
                      f"RMSE {metrics(*predict(model, loader, y_mean, y_std))['rmse']:.3f} kcal/mol")
        rmse = metrics(*predict(model, loader, y_mean, y_std))["rmse"]
        print("PASS: the pipeline can fit data" if rmse < 0.1 * max(y.std(), 1e-6) + 0.05
              else "FAIL: could not memorise a handful of graphs, something is wrong")
        return

    # ---------------------------------------------------------------- final model for explanations
    if args.final:
        excl = set()
        if args.exclude_group or args.exclude_protein:
            plat = pd.read_csv(ROOT / "data" / "processed" / "platinum_split.csv")
            if args.exclude_group:
                excl |= set(plat.index[plat["group"].isin(args.exclude_group)])
            if args.exclude_protein:
                excl |= set(plat.index[plat["protein"].str.contains(args.exclude_protein, case=False,
                                                                    na=False, regex=True)])
        held = [g for g in graphs if int(g.row) in excl]
        pool = [g for g in graphs if int(g.row) not in excl]
        if excl:
            if not held:
                sys.exit("nothing matched the exclusion; check the group id / regex")
            m = plat.loc[sorted({int(g.row) for g in held})]
            print(f"held out {len(held)} graphs:")
            print(m.groupby(["group", "protein", "ligand_id"]).size().rename("n").to_string())
        idx = np.random.default_rng(args.seed).permutation(len(pool))
        n_val = max(1, len(pool) // 10)
        val, train = [pool[i] for i in idx[:n_val]], [pool[i] for i in idx[n_val:]]
        model, y_mean, y_std = fit(train, val, args)
        suffix = ""
        if excl:
            slug = "-".join(args.exclude_group) if args.exclude_group else ""
            if args.exclude_protein:
                slug = (slug + "-" if slug else "") + "".join(c for c in args.exclude_protein if c.isalnum())[:20]
            suffix = f"_without_{slug}"
        ckpt = ROOT / "results" / "checkpoints" / f"ddg_{tag}_final{suffix}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "y_mean": y_mean, "y_std": y_std, "args": vars(args),
                    "excluded_rows": sorted(int(r) for r in excl)}, ckpt)
        print(f"saved -> {ckpt}")
        if held:
            yt, yp = predict(model, DataLoader(held, batch_size=128), y_mean, y_std)
            print(f"held-out family (n={len(held)}):", fmt(metrics(yt, yp)))
        return

    # ---------------------------------------------------------------- 5-fold grouped CV
    if args.cv:
        run_cv(graphs, args, tag)
        return

    # ---------------------------------------------------------------- one split
    parts = {s: [g for g in graphs if getattr(g, args.split) == s] for s in ("train", "val", "test")}
    print({k: len(v) for k, v in parts.items()}, f"| split: {args.split}")
    y_tr = np.array([float(g.y) for g in parts["train"]])
    for s in ("val", "test"):
        yt = np.array([float(g.y) for g in parts[s]])
        print(f"baseline (train mean) on {s}: RMSE {np.sqrt(np.mean((yt - y_tr.mean()) ** 2)):.3f}")
    model, y_mean, y_std = fit(parts["train"], parts["val"], args)
    ckpt = ROOT / "results" / "checkpoints" / f"ddg_{tag}_{args.split}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "y_mean": y_mean, "y_std": y_std, "args": vars(args)}, ckpt)

    print(f"\n=== best checkpoint ({tag}, {args.split}) ===")
    rows = []
    for s in ("train", "val", "test"):
        yt, yp = predict(model, DataLoader(parts[s], batch_size=128), y_mean, y_std)
        print(f"{s:5s} {fmt(metrics(yt, yp))}")
        for g, a, p in zip(parts[s], yt, yp):
            rows.append({"split": s, "row": g.row, "pdb_id": g.pdb_id, "mutation": g.mutation,
                         "group": g.group, "y_true": a, "y_pred": p})
    out = ROOT / "results" / f"ddg_predictions_{tag}_{args.split}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"saved -> {ckpt}\n         {out}")


if __name__ == "__main__":
    main()