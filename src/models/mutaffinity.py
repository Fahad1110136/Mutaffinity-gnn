"""
The three graphs of a complex are processed in parallel, inside one
heterogeneous message-passing layer:

    protein graph       residue --near-->     residue     (GCN in layer 1, GAT after)
    ligand graph        atom    --bond-->     atom        (GCN in layer 1, GAT after)
    interaction graph   residue <--contacts-> atom        (GAT, typed contact edges)

Their outputs are then combined into one pooled representation:

    [ mean over pocket residues | mean over ligand atoms |
      embedding of the mutated residue(s) | raw mutation features ]  ->  MLP  ->  ddG

The mutated residue is read out directly, so the mutation signal does not depend on
message passing reaching the ligand (about 6% of Platinum mutations are too far away).
Convention: ddG > 0 means the mutation weakens binding.

Two heads share one encoder: `affinity_head` (pre-training on PDBbind, no mutation) and
`head` (ddG fine-tuning on Platinum).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, HeteroConv
from torch_geometric.utils import scatter

# columns of the residue feature matrix written by featurize.py
MUT_FLAG_COL = 31
MUT_SLICE = slice(32, 55)


class _GCN(nn.Module):
    """GCNConv that ignores edge attributes (HeteroConv passes them to every conv)."""

    def __init__(self, channels):
        super().__init__()
        self.conv = GCNConv(channels, channels)

    def forward(self, x, edge_index, edge_attr=None):
        return self.conv(x, edge_index)


class MutAffinityGNN(nn.Module):
    def __init__(self, res_dim=55, atom_dim=22, near_dim=2, bond_dim=7, contact_dim=5,
                 hidden=64, heads=4, layers=3, dropout=0.2, readout="full"):
        super().__init__()
        assert hidden % heads == 0 and readout in ("full", "mut")
        self.dropout = dropout
        self.readout = readout
        self.res_in = nn.Sequential(nn.Linear(res_dim, hidden), nn.ELU())
        self.atom_in = nn.Sequential(nn.Linear(atom_dim, hidden), nn.ELU())

        self.convs = nn.ModuleList()
        self.norm_res = nn.ModuleList()
        self.norm_atom = nn.ModuleList()
        per_head = hidden // heads
        for layer in range(layers):
            if layer == 0:                                   # GCN smoothing first
                near, bond = _GCN(hidden), _GCN(hidden)
            else:                                            # then attention (explainability)
                near = GATv2Conv(hidden, per_head, heads=heads, edge_dim=near_dim)
                bond = GATv2Conv(hidden, per_head, heads=heads, edge_dim=bond_dim)
            contacts = GATv2Conv((hidden, hidden), per_head, heads=heads, edge_dim=contact_dim,
                                 add_self_loops=False)
            rev = GATv2Conv((hidden, hidden), per_head, heads=heads, edge_dim=contact_dim,
                            add_self_loops=False)
            self.convs.append(HeteroConv({
                ("residue", "near", "residue"): near,
                ("atom", "bond", "atom"): bond,
                ("residue", "contacts", "atom"): contacts,
                ("atom", "rev_contacts", "residue"): rev,
            }, aggr="sum"))
            self.norm_res.append(nn.LayerNorm(hidden))
            self.norm_atom.append(nn.LayerNorm(hidden))

        mut_dim = MUT_SLICE.stop - MUT_SLICE.start

        def make_head(in_dim):
            return nn.Sequential(
                nn.Linear(in_dim, 128), nn.ELU(), nn.Dropout(dropout),
                nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1))

        full_dim = 3 * hidden + mut_dim
        # readout "full": pocket + ligand + mutation;  "mut": mutation-centred only, which gives
        # the head no way to memorise protein/ligand identity (ddG is a within-complex effect)
        self.head = make_head(full_dim if readout == "full" else hidden + mut_dim)   # ddG
        self.affinity_head = make_head(full_dim)                                     # pAffinity

    def encode(self, data):
        """Node embeddings after message passing: dict(residue=..., atom=...)."""
        h = {"residue": self.res_in(data["residue"].x), "atom": self.atom_in(data["atom"].x)}
        for conv, nr, na in zip(self.convs, self.norm_res, self.norm_atom):
            out = conv(h, data.edge_index_dict, data.edge_attr_dict)
            h = {
                "residue": nr(h["residue"] + F.dropout(F.elu(out["residue"]), self.dropout, self.training)),
                "atom": na(h["atom"] + F.dropout(F.elu(out["atom"]), self.dropout, self.training)),
            }
        return h

    def forward(self, data, task="ddg"):
        """task: 'ddg' (mutation effect) or 'affinity' (absolute binding, pre-training)."""
        h = self.encode(data)
        res, atom = h["residue"], h["atom"]
        b_res, b_atom, n = data["residue"].batch, data["atom"].batch, data.num_graphs

        pool_res = scatter(res, b_res, dim=0, dim_size=n, reduce="mean")
        pool_atom = scatter(atom, b_atom, dim=0, dim_size=n, reduce="mean")

        x = data["residue"].x
        w = (x[:, MUT_FLAG_COL] > 0.5).float().unsqueeze(1)          # mutated residue nodes
        cnt = scatter(w, b_res, dim=0, dim_size=n, reduce="sum").clamp(min=1.0)
        pool_mut = scatter(res * w, b_res, dim=0, dim_size=n, reduce="sum") / cnt
        mut_raw = scatter(x[:, MUT_SLICE] * w, b_res, dim=0, dim_size=n, reduce="sum") / cnt

        if task == "ddg" and self.readout == "mut":
            return self.head(torch.cat([pool_mut, mut_raw], dim=1)).squeeze(-1)
        z = torch.cat([pool_res, pool_atom, pool_mut, mut_raw], dim=1)
        head = self.head if task == "ddg" else self.affinity_head
        return head(z).squeeze(-1)