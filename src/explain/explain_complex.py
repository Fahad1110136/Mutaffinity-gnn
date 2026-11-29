"""
Run:
python src/explain/explain_complex.py --ckpt results/checkpoints/ddg_scratch_mut_final.pt --row 0
python src/explain/explain_complex.py --ckpt ... --pdb 2IEN --ligand 017 --smiles "<SMILES>" --chain A --mutation I84V
Output: 
esidues.csv, contacts_top.csv, saturation.csv, importance.png, saturation_heatmap.png.  
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Batch, HeteroData
from torch_geometric.nn import GATv2Conv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from graphs.featurize import AA, Protein, build_graph, mutation_block, to_hetero  # noqa: E402
from models.mutaffinity import MUT_FLAG_COL, MUT_SLICE, MutAffinityGNN  # noqa: E402

PROC = ROOT / "data" / "processed"
STRUCT = ROOT / "data" / "raw" / "platinum" / "structures"
DIST_COL = 30


# ------------------------------------------------------------------ model + prediction
def load_model(path):
    ck = torch.load(path, weights_only=False)
    a = ck["args"]
    model = MutAffinityGNN(hidden=a["hidden"], layers=a["layers"], dropout=0.0,
                           readout=a.get("readout", "full"))
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck["y_mean"], ck["y_std"], set(ck.get("excluded_rows", []))


@torch.no_grad()
def predict(model, graphs, y_mean, y_std, batch=256):
    out = []
    for i in range(0, len(graphs), batch):
        out.append(model(Batch.from_data_list(graphs[i:i + batch])).numpy() * y_std + y_mean)
    return np.concatenate(out)


def build(pdb, ligand, smiles, mutation=None):
    prot = Protein(STRUCT / f"{pdb.upper()}.pdb")
    g, info = build_graph(prot, ligand, smiles, mutation)
    if g is None:
        sys.exit(f"could not build the graph: {info}")
    return to_hetero(g), g["res_label"], info, prot, g["res_index"]


# ------------------------------------------------------------------ 1. attention
@torch.no_grad()
def attention(model, data):
    """Re-run the encoder and collect GAT attention (mean over heads) per layer and edge type."""
    h = {"residue": model.res_in(data["residue"].x), "atom": model.atom_in(data["atom"].x)}
    ei, ea = data.edge_index_dict, data.edge_attr_dict
    records = []
    for layer, (conv, nr, na) in enumerate(zip(model.convs, model.norm_res, model.norm_atom)):
        outs = {"residue": [], "atom": []}
        for key, c in conv.convs.items():
            et = tuple(key) if isinstance(key, (tuple, list)) else tuple(key.split("__"))
            src, rel, dst = et
            x = h[src] if src == dst else (h[src], h[dst])
            if isinstance(c, GATv2Conv):
                out, (idx, alpha) = c(x, ei[et], ea[et], return_attention_weights=True)
                records.append((layer, et, idx, alpha.mean(1)))
            else:
                out = c(x, ei[et], ea[et])
            outs[dst].append(out)
        out = {k: torch.stack(v).sum(0) for k, v in outs.items() if v}
        h = {"residue": nr(h["residue"] + F.elu(out["residue"])),
             "atom": na(h["atom"] + F.elu(out["atom"]))}
    return h, records


def attention_scores(model, data):
    n = data["residue"].x.shape[0]
    mut = (data["residue"].x[:, MUT_FLAG_COL] > 0.5)
    to_lig, to_mut = np.zeros(n), np.zeros(n)
    n_c = n_m = 0
    _, records = attention(model, data)
    for layer, et, idx, alpha in records:
        if et == ("residue", "contacts", "atom"):             # atom <- residue
            np.add.at(to_lig, idx[0].numpy(), alpha.numpy())
            n_c += 1
        elif et == ("residue", "near", "residue"):            # mutated residue <- neighbour
            sel = mut[idx[1]].numpy()
            np.add.at(to_mut, idx[0].numpy()[sel], alpha.numpy()[sel])
            n_m += 1
    to_lig /= max(n_c, 1)
    to_mut /= max(n_m, 1)
    return to_lig / max(to_lig.sum(), 1e-9), to_mut / max(to_mut.sum(), 1e-9)


# ------------------------------------------------------------------ 2. GNNExplainer
class _Wrapper(nn.Module):
    """Gives the model the (x_dict, edge_index_dict, ...) signature PyG explainers expect."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x_dict, edge_index_dict, edge_attr_dict, mut_mask):
        d = HeteroData()
        for k, v in x_dict.items():
            d[k].x = v
            d[k].batch = torch.zeros(v.shape[0], dtype=torch.long)
        d["residue"].mut_mask = mut_mask
        for et, e in edge_index_dict.items():
            d[et].edge_index = e
            d[et].edge_attr = edge_attr_dict[et]
        return self.model(d)


def gnn_explainer(model, data, epochs=200, seed=0):
    from torch_geometric.explain import Explainer, GNNExplainer

    torch.manual_seed(seed)
    explainer = Explainer(
        model=_Wrapper(model), algorithm=GNNExplainer(epochs=epochs, lr=0.01),
        explanation_type="model", node_mask_type="object", edge_mask_type="object",
        model_config=dict(mode="regression", task_level="graph", return_type="raw"))
    x_dict = {k: data[k].x for k in ("residue", "atom")}
    exp = explainer(x_dict, data.edge_index_dict, edge_attr_dict=data.edge_attr_dict,
                    mut_mask=data["residue"].mut_mask)
    node = exp.node_mask_dict["residue"].detach().view(-1).numpy()
    edges = {et: m.detach().numpy() for et, m in exp.edge_mask_dict.items()}
    return node, edges


# ------------------------------------------------------------------ 3/4. in-silico mutagenesis
def saturation(model, y_mean, y_std, data, prot, res_index):
    """Predicted ddG for every substitution at every pocket residue (structure unchanged:
    a mutation only edits that node's mutation block, exactly as during training).
    In homo-oligomers the equivalent residue of every chain in the pocket is mutated together,
    as it was when the model was trained."""
    x0 = data["residue"].x
    wt_idx = x0[:, :21].argmax(1).numpy()
    node_of = {int(ri): n for n, ri in enumerate(res_index)}
    variants, meta = [], []
    for i in range(x0.shape[0]):
        if wt_idx[i] >= 20:
            continue
        chain, resnum, icode = prot.keys[int(res_index[i])]
        copies, canon = {i}, resnum
        if not icode:
            equiv = prot.find_mutated(chain, resnum)       # same residue in every chain (all, not just pocket)
            copies |= {node_of[r] for r in equiv if r in node_of}
            if equiv:                                       # numbering of the first chain = literature numbering
                canon = min((prot.keys[r][0], prot.keys[r][1]) for r in equiv)[1]
        for m in AA:
            if m == AA[wt_idx[i]]:
                continue
            d = data.clone()
            x = d["residue"].x.clone()
            mask = torch.zeros(x.shape[0], dtype=torch.bool)
            for c in copies:
                x[c, MUT_FLAG_COL] = 1.0
                x[c, MUT_SLICE] = torch.tensor(mutation_block(AA[wt_idx[i]], m), dtype=torch.float32)
                mask[c] = True
            d["residue"].x, d["residue"].mut_mask = x, mask
            variants.append(d)
            meta.append((i, AA[wt_idx[i]], m, canon))
    pred = predict(model, variants, y_mean, y_std)
    return pd.DataFrame(meta, columns=["node", "wt", "mt", "canon"]).assign(ddg_pred=pred)


# ------------------------------------------------------------------ plots
def heatmap(sat, labels, wt, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = np.full((len(labels), 20), np.nan)
    for r in sat.itertuples():
        M[r.node, AA.index(r.mt)] = r.ddg_pred
    lim = np.nanmax(np.abs(M))
    fig, ax = plt.subplots(figsize=(8, max(5, 0.19 * len(labels))))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(20), list(AA))
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    ax.set_xlabel("substituted residue")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label="predicted ddG (kcal/mol); red = weaker binding")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def importance_plot(df, mut_nodes, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = [("gnnexplainer", "GNNExplainer node mask"), ("attn_ligand", "attention: ligand -> residue"),
            ("ala_ddg", "alanine scan: predicted ddG")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (c, name) in zip(axes, cols):
        if df[c].isna().all():
            ax.axis("off")
            continue
        top = df.sort_values(c, ascending=False).head(15).iloc[::-1]
        colors = ["gold" if n in mut_nodes else "tab:blue" for n in top["node"]]
        ax.barh(top["label"], top[c], color=colors)
        ax.set_title(name, fontsize=10)
        ax.tick_params(labelsize=7)
    fig.suptitle(title + "   (gold = mutated residue)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ validation against measurements
def validate(sat, labels, row, plat, pool_rows):
    """Compare the scan with experimentally measured mutations of the same ligand
    (pool_rows = the held-out protein family when the checkpoint excluded it)."""
    ok = plat["use_for_finetune"] if "use_for_finetune" in plat else True
    exp = plat.loc[sorted(pool_rows)]
    exp = exp[(exp["ligand_id"].astype(str) == str(row["ligand_id"])) & (ok.loc[exp.index] if hasattr(ok, "loc") else True)]
    if exp.empty:
        print("validate: no experimental rows for this ligand")
        return
    index = {l: i for i, l in enumerate(labels)}
    lookup = {(r.node, r.mt): r.ddg_pred for r in sat.itertuples()}
    hits = []
    for r in exp.itertuples():
        for lab, i in index.items():
            ch, rest = lab.split(":")
            if ch == str(r.chain) and rest[1:] == str(int(r.resnum)) and rest[0] == r.wt_aa:
                if (i, r.mt_aa) in lookup:
                    hits.append((r.mutation, r.ddg, lookup[(i, r.mt_aa)], i))
                break
    print(f"validate: {len(hits)}/{len(exp)} measured mutations matched to the scanned pocket "
          "(same chain, residue number and wild-type residue)")
    if len(hits) < 5:
        return
    h = pd.DataFrame(hits, columns=["mutation", "exp", "pred", "node"])
    print(f"  substitution level:  Spearman(pred, exp) = {spearmanr(h['pred'], h['exp'])[0]:.3f}  (n={len(h)})")
    pos = h.groupby("node").agg(exp=("exp", "max"), pred=("pred", "max"))
    if 0 < (pos["exp"] > 1).sum() < len(pos):
        print(f"  position level:      AUROC(max predicted ddG vs measured ddG>1) = "
              f"{roc_auc_score(pos['exp'] > 1, pos['pred']):.3f}  ({len(pos)} positions)")
    top = sat.groupby("node")["ddg_pred"].max().sort_values(ascending=False).head(10).index
    known = set(h.loc[h["exp"] > 1, "node"])
    print(f"  top-10 scanned positions that carry a measured ddG>1 mutation: {len(known & set(top))}/{len(known)}")


def known_positions(sat, known, xres, n_perm=10000, seed=0):
    """Do literature resistance positions rank high in the saturation scan?

    Positions are canonical (equivalent residues of all chains share the first chain's number).
    The model is compared with simple one-feature controls, because literature hotspots tend to
    be buried hydrophobic pocket residues: closeness to the ligand, buriedness, wild-type
    hydrophobicity and wild-type size. Each AUROC comes with a permutation p-value."""
    from scipy.stats import rankdata

    xres = np.asarray(xres)
    per_node = pd.DataFrame({"dist": xres[:, DIST_COL] * 10, "sasa": xres[:, 21],
                             "hydro": xres[:, 25], "vol": xres[:, 26]})
    d = sat.join(per_node, on="node")
    pos = d.groupby("canon").agg(score=("ddg_pred", "mean"), dist=("dist", "min"), sasa=("sasa", "mean"),
                                 hydro=("hydro", "mean"), vol=("vol", "mean"))
    lab = pos.index.isin(list(known)).astype(int)
    n, k = len(pos), int(lab.sum())
    print(f"\nliterature positions {sorted(known)}: {k} of them lie in the scanned pocket "
          f"({n} distinct positions scanned)")
    if not 0 < k < n:
        return pos
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(lab) for _ in range(n_perm)]

    def run(name, score):
        r = rankdata(score)
        f = lambda l: (r[l == 1].sum() - k * (k + 1) / 2) / (k * (n - k))
        obs = f(lab)
        p = (1 + sum(f(q) >= obs for q in perms)) / (n_perm + 1)
        print(f"  AUROC, {name:32s}: {obs:.3f}   (permutation p = {p:.4f})")
        return obs

    model = run("MODEL saturation sensitivity", pos["score"].to_numpy())
    controls = {
        "control: closeness to ligand": -pos["dist"].to_numpy(),
        "control: buriedness (low SASA)": -pos["sasa"].to_numpy(),
        "control: wild-type hydrophobicity": pos["hydro"].to_numpy(),
        "control: wild-type size": pos["vol"].to_numpy(),
    }
    res = {nm: run(nm, sc) for nm, sc in controls.items()}
    print(f"  Spearman(model sensitivity, buriedness) = {spearmanr(pos['score'], -pos['sasa'])[0]:+.2f}; "
          f"(model, wt hydrophobicity) = {spearmanr(pos['score'], pos['hydro'])[0]:+.2f}")
    top = pos["score"].sort_values(ascending=False).head(10)
    print(f"  top-10 most sensitive positions: {[int(p) for p in top.index]} | in literature list: "
          f"{[int(p) for p in top.index if p in known]}")
    best_nm = max(res, key=res.get)
    print(f"  => best simple control: {best_nm} ({res[best_nm]:.3f}). " + (
        "The model beats every simple control by >0.05." if model - res[best_nm] > 0.05 else
        "The model does NOT clearly beat the best simple control: report it as recovering "
        "buried-hydrophobic-pocket chemistry, not as learned resistance knowledge."))
    return pos


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--row", type=int, help="row index in data/processed/platinum_split.csv")
    ap.add_argument("--pdb")
    ap.add_argument("--ligand")
    ap.add_argument("--smiles")
    ap.add_argument("--chain", default="A")
    ap.add_argument("--mutation", help="e.g. I84V; omit to explain the wild-type complex")
    ap.add_argument("--epochs", type=int, default=200, help="GNNExplainer epochs")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--known", nargs="*", type=int,
                    help="literature resistance positions, e.g. 11 32 33 47 50 54 74 76 84 89")
    args = ap.parse_args(argv)

    model, y_mean, y_std, excluded_rows = load_model(args.ckpt)
    plat, row = None, None
    if args.row is not None:
        plat = pd.read_csv(PROC / "platinum_split.csv")
        qc = pd.read_csv(PROC / "platinum_structure_qc.csv").set_index("row")
        row = plat.loc[args.row]
        pdb = str(qc.loc[args.row, "graph_pdb"]).upper()
        ligand, smiles, chain = str(row["ligand_id"]), row["smiles"], row["chain"]
        mutation = dict(chain=chain, resnum=int(row["resnum"]), wt_aa=row["wt_aa"], mt_aa=row["mt_aa"])
        mname = row["mutation"]
        print(f"Platinum row {args.row}: {pdb} {mname} ligand {ligand}  experimental ddG = {row['ddg']:.2f}")
    else:
        pdb, ligand, smiles, chain = args.pdb.upper(), args.ligand, args.smiles, args.chain
        mname = args.mutation or "WT"
        mutation = None
        if args.mutation:
            mutation = dict(chain=chain, resnum=int(args.mutation[1:-1]), wt_aa=args.mutation[0],
                            mt_aa=args.mutation[-1])

    out = ROOT / "results" / "explain" / f"{pdb}_{mname}"
    out.mkdir(parents=True, exist_ok=True)

    # graph WITH the mutation: prediction, attention, GNNExplainer
    data, labels, info, _, _ = build(pdb, ligand, smiles, mutation)
    pred = float(predict(model, [data], y_mean, y_std)[0])
    mut_nodes = set(np.where(data["residue"].mut_mask.numpy())[0].tolist())
    to_lig, to_mut = attention_scores(model, data)
    if mutation is not None:
        print(f"predicted ddG = {pred:.2f} kcal/mol | pocket graph: {info['n_res']} residues, "
              f"{info['n_atoms']} ligand atoms, {info['n_contacts']} contacts")
        node_mask, edge_masks = gnn_explainer(model, data, epochs=args.epochs)
    else:
        print(f"no mutation given: pocket graph with {info['n_res']} residues, {info['n_atoms']} ligand atoms.\n"
              "Only the attention view and the mutagenesis scans are meaningful here "
              "(a ddG prediction and a GNNExplainer mask need a mutated residue).")
        node_mask, edge_masks = np.full(len(labels), np.nan), None

    # graph WITHOUT the mutation: scanning over every pocket residue
    base, base_labels, _, base_prot, base_index = build(pdb, ligand, smiles, None)
    sat = saturation(model, y_mean, y_std, base, base_prot, base_index)
    ala = sat[sat["mt"] == "A"].set_index("node")["ddg_pred"]

    df = pd.DataFrame({"node": range(len(labels)), "label": labels,
                       "dist_to_ligand": data["residue"].x[:, DIST_COL].numpy() * 10,
                       "is_mutated": [i in mut_nodes for i in range(len(labels))],
                       "gnnexplainer": node_mask, "attn_ligand": to_lig, "attn_mutation": to_mut})
    base_df = pd.DataFrame({"label": base_labels, "node": range(len(base_labels))})
    base_df["ala_ddg"] = base_df["node"].map(ala)
    df = df.merge(base_df[["label", "ala_ddg"]], on="label", how="left")
    df.to_csv(out / "residues.csv", index=False)
    sat.assign(label=[base_labels[i] for i in sat["node"]]).to_csv(out / "saturation.csv", index=False)

    # most important ligand contacts according to GNNExplainer
    if edge_masks is not None:
        et = ("residue", "contacts", "atom")
        ce = data.edge_index_dict[et].numpy()
        ctop = pd.DataFrame({"residue": [labels[i] for i in ce[0]], "ligand_atom": ce[1],
                             "mask": edge_masks[et], "distance": data.edge_attr_dict[et][:, 0].numpy() * 4.5})
        ctop.sort_values("mask", ascending=False).head(25).to_csv(out / "contacts_top.csv", index=False)

    title = f"{pdb} {mname}" + (f" (predicted ddG {pred:.2f})" if mutation is not None else " (wild type)")
    importance_plot(df.assign(ala_ddg=df["ala_ddg"].fillna(df["ala_ddg"].min())), mut_nodes,
                    out / "importance.png", title)
    heatmap(sat, base_labels, None, out / "saturation_heatmap.png", f"{pdb}: saturation scan, pocket residues")

    rank_by = "gnnexplainer" if mutation is not None else "attn_ligand"
    print(f"\ntop residues by {rank_by}:")
    for r in df.sort_values(rank_by, ascending=False).head(8).itertuples():
        print(f"  {r.label:10s} mask {r.gnnexplainer:.2f}  attn->ligand {r.attn_ligand:.3f}  "
              f"ala-scan {'n/a' if np.isnan(r.ala_ddg) else format(r.ala_ddg, '+.2f')}  dist {r.dist_to_ligand:.1f} A{'  <- mutated' if r.is_mutated else ''}")
    print("\nagreement between explanation methods (Spearman over pocket residues):")
    for a, b in (("gnnexplainer", "attn_ligand"), ("gnnexplainer", "ala_ddg"), ("attn_ligand", "ala_ddg")):
        d = df[[a, b]].dropna()
        if len(d) >= 5:
            print(f"  {a:13s} vs {b:12s} {spearmanr(d[a], d[b])[0]:+.2f}")
    if args.known:
        known_positions(sat, set(args.known), base["residue"].x.numpy())
        if row is not None and args.row not in excluded_rows:
            print("WARNING: this checkpoint was trained on this protein; treat the literature check as in-sample.")
    if args.validate and row is not None:
        if args.row in excluded_rows:
            pool = excluded_rows
        else:
            print("\nWARNING: this checkpoint was trained on this protein, so the validation below is "
                  "in-sample (use train_ddg.py --final --exclude-protein ... for an honest test).")
            pool = set(plat.index[plat["group"] == row["group"]])
        validate(sat, base_labels, row, plat, pool)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()