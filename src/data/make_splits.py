"""
Run after build_labels.py, from the project root:
    python src/data/make_splits.py

Outputs (data/processed/):
    platinum_split.csv   adds: random_split, grouped_split, cv_fold
    pdbbind_split.csv    adds: split  (random for now, see note)

Platinum is split two ways, as promised in the proposal:
  * random_split  - rows shuffled (optimistic, leaks protein families)
  * grouped_split - every protein (UniProt) lands in exactly ONE of
                    train/val/test (the honest estimate)
  * cv_fold       - 5-fold GroupKFold over proteins
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
SEED = 42
FRAC = {"train": 0.8, "val": 0.1, "test": 0.1}


def random_split(n, rng, frac=FRAC):
    order = rng.permutation(n)
    n_tr, n_va = int(frac["train"] * n), int(frac["val"] * n)
    if frac["test"] == 0:       
        n_va = n - n_tr
    labels = np.empty(n, dtype=object)
    labels[order[:n_tr]] = "train"
    labels[order[n_tr:n_tr + n_va]] = "val"
    labels[order[n_tr + n_va:]] = "test"
    return labels


def grouped_split(groups, rng, frac=FRAC):
    """Greedy: biggest groups first, each goes to the split with the largest
    remaining deficit. Whole groups never straddle splits."""
    sizes = pd.Series(groups).value_counts()

    names = list(sizes.index)
    rng.shuffle(names)
    names.sort(key=lambda g: -sizes[g])
    n = len(groups)
    target = {k: v * n for k, v in frac.items()}
    cur = {k: 0 for k in frac}
    assign = {}
    for g in names:
        k = max(frac, key=lambda s: target[s] - cur[s])
        assign[g] = k
        cur[k] += sizes[g]
    return pd.Series(groups).map(assign).to_numpy()


def main():
    rng = np.random.default_rng(SEED)

    # ---------------- Platinum ----------------
    plat = pd.read_csv(PROC / "platinum_ddg.csv")
    plat["random_split"] = ""
    plat["grouped_split"] = ""
    plat["cv_fold"] = -1
    use = plat["use_for_finetune"]
    sub = plat[use]

    plat.loc[use, "random_split"] = random_split(len(sub), rng)
    plat.loc[use, "grouped_split"] = grouped_split(sub["group"].to_numpy(), rng)

    n_groups = sub["group"].nunique()
    k = min(5, n_groups)
    folds = np.full(len(sub), -1)
    for f, (_, te) in enumerate(GroupKFold(n_splits=k).split(sub, groups=sub["group"])):
        folds[te] = f
    plat.loc[use, "cv_fold"] = folds
    plat.to_csv(PROC / "platinum_split.csv", index=False)

    print("=== Platinum splits (usable rows only) ===")
    s = plat[use]
    print("random :", s["random_split"].value_counts().to_dict())
    print("grouped:", s["grouped_split"].value_counts().to_dict())
    for sp in ("train", "val", "test"):
        gs = s.loc[s["grouped_split"] == sp, "group"].nunique()
        print(f"  grouped {sp:5s}: {gs} proteins")
    tr = set(s.loc[s["grouped_split"] == "train", "group"])
    te = set(s.loc[s["grouped_split"] == "test", "group"])
    va = set(s.loc[s["grouped_split"] == "val", "group"])
    print("protein overlap train/test:", len(tr & te), " train/val:", len(tr & va), " (must be 0)")
    print("CV fold sizes:", s["cv_fold"].value_counts().sort_index().to_dict())
    print(f"saved -> {PROC / 'platinum_split.csv'}")

    # ---------------- PDBbind ----------------
    pb = pd.read_csv(PROC / "pdbbind_labels.csv")
    pb["split"] = ""
    ok = pb["pretrain_ok"]
    pb.loc[ok, "split"] = random_split(int(ok.sum()), rng, {"train": 0.9, "val": 0.1, "test": 0.0})
    pb.to_csv(PROC / "pdbbind_split.csv", index=False)
    print("\n=== PDBbind pre-training split ===")
    print(pb.loc[ok, "split"].value_counts().to_dict())
    print("NOTE: random split for now; PDBbind has no protein ids in the index.")
    print(f"saved -> {PROC / 'pdbbind_split.csv'}")


if __name__ == "__main__":
    main()