"""
Three graphs per complex (as in the proposal):
  * protein graph      nodes = pocket residues (+ mutated residue and its neighbours)
                       edges = CA-CA <= 8 A
  * ligand graph       nodes = heavy atoms, edges = covalent bonds (RDKit)
  * interaction graph  residue -> ligand-atom contact edges (<= 4.5 A) typed as
                       hydrogen bond / ionic / hydrophobic / other contact

Mutation information is written onto the mutated residue node (the node
identity always encodes the WILD-TYPE residue, even when the structure is the
mutant one), as described in the proposal.

Everything except `to_hetero` is NumPy/RDKit only.
"""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDetermineBonds
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

RDLogger.DisableLog("rdApp.*")

POCKET_CUTOFF = 8.0     # residue kept if any heavy atom is this close to the ligand
RR_CUTOFF = 8.0         # CA-CA edges of the protein graph
CONTACT_CUTOFF = 4.5    # residue-ligand contact edges
HBOND_CUTOFF = 3.5

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "HID": "H", "HIE": "H", "HIP": "H",
}
# Kyte-Doolittle hydropathy, Zamyatnin volume (A^3), charge at pH 7
KD = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                   1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3]))
VOL = dict(zip(AA, [88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7, 168.6,
                    166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0, 116.1, 140.0,
                    227.8, 193.6]))
CHG = {a: 0.0 for a in AA}
CHG.update({"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1})
AROMATIC, POLAR = set("FWYH"), set("STNQYCH")
# Tien et al. 2013 theoretical maximum accessible surface area (A^2)
MAX_ASA = dict(zip(AA, [129, 167, 193, 223, 240, 104, 224, 197, 236, 201,
                        224, 195, 159, 225, 274, 155, 172, 174, 285, 263]))
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}
IONIC = {("LYS", "NZ"): 1, ("ARG", "NE"): 1, ("ARG", "NH1"): 1, ("ARG", "NH2"): 1,
         ("ASP", "OD1"): -1, ("ASP", "OD2"): -1, ("GLU", "OE1"): -1, ("GLU", "OE2"): -1}

LIG_ELEMS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
BT = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]

RES_DIM = 21 + 1 + 3 + 5 + 1 + 1 + 23   # 55
ATOM_DIM = 22
BOND_DIM = 7
RR_DIM, CONTACT_DIM = 2, 5


# ============================================================ PDB + geometry
def parse_pdb(path):
    """Minimal fixed-column reader: first model, altloc ' '/'A', no hydrogens."""
    res = {}
    het = defaultdict(list)
    for line in Path(path).read_text(errors="ignore").splitlines():
        rec = line[:6]
        if rec.startswith("ENDMDL"):
            break
        if rec not in ("ATOM  ", "HETATM") or len(line) < 54 or line[16] not in " A":
            continue
        name = line[12:16].strip()
        elem = (line[76:78].strip() or name.lstrip("0123456789")[:1]).capitalize()
        if elem in ("H", "D"):
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            resnum = int(line[22:26])
        except ValueError:
            continue
        chain, icode, resname = line[21], line[26].strip(), line[17:20].strip()
        if rec == "ATOM  ":
            d = res.setdefault((chain, resnum, icode),
                               {"resname": resname, "names": [], "elems": [], "xyz": []})
            d["names"].append(name)
            d["elems"].append(elem)
            d["xyz"].append(xyz)
        elif resname != "HOH":
            het[(resname, chain, resnum, icode)].append((line, xyz))
    return res, het


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def atom_sasa(xyz, elems, probe=1.4, n_points=96, only=None):
    """Shrake-Rupley solvent accessible surface per atom (pure NumPy/SciPy).

    `only`: optional boolean mask; SASA is computed just for those atoms (others 0)."""
    i = np.arange(n_points) + 0.5
    phi = np.arccos(1 - 2 * i / n_points)
    theta = np.pi * (1 + 5 ** 0.5) * i
    pts = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    r = np.array([VDW.get(e, 1.8) for e in elems]) + probe
    tree = cKDTree(xyz)
    out = np.zeros(len(xyz))
    todo = np.where(only)[0] if only is not None else range(len(xyz))
    for a in todo:
        nb = [j for j in tree.query_ball_point(xyz[a], r[a] + r.max()) if j != a]
        sp = xyz[a] + r[a] * pts
        if nb:
            d = np.linalg.norm(sp[:, None, :] - xyz[nb][None, :, :], axis=2)
            buried = (d < r[nb][None, :]).any(axis=1)
        else:
            buried = np.zeros(n_points, bool)
        out[a] = 4 * np.pi * r[a] ** 2 * (1 - buried.mean())
    return out


class Protein:
    """Parsed structure with per-residue SASA and 3-state secondary structure."""

    def __init__(self, path, center=None, crop=None):
        """`center`/`crop`: keep only residues within `crop` A of the ligand coordinates
        (SASA is then computed only for atoms near the pocket). Used for PDBbind."""
        res, self.het = parse_pdb(path)
        if center is not None:
            ltree = cKDTree(np.asarray(center))
            res = {k: d for k, d in res.items() if ltree.query(np.asarray(d["xyz"]))[0].min() <= crop}
        self.keys, self.resnames, self.aa, self.bb = [], [], [], []
        xyz, elem, name, atom_res, start = [], [], [], [], []
        for key, d in res.items():
            if "CA" not in d["names"]:
                continue
            i = len(self.keys)
            self.keys.append(key)
            self.resnames.append(d["resname"])
            self.aa.append(AA3.get(d["resname"], "X"))
            a = np.array(d["xyz"])
            self.bb.append({n: a[d["names"].index(n)] for n in ("N", "CA", "C") if n in d["names"]})
            start.append(len(xyz))
            xyz.extend(d["xyz"])
            elem.extend(d["elems"])
            name.extend(d["names"])
            atom_res.extend([i] * len(d["names"]))
        self.xyz, self.elem = np.array(xyz), np.array(elem)
        self.name, self.atom_res = np.array(name), np.array(atom_res)
        self.start = np.array(start)
        self.end = np.append(self.start[1:], len(self.xyz))
        self.ca = np.array([b["CA"] for b in self.bb])
        self.index = {(k[0], k[1]): i for i, k in enumerate(self.keys) if k[2] == ""}
        only = None
        if center is not None:
            only = cKDTree(np.asarray(center)).query(self.xyz)[0] <= POCKET_CUTOFF + 2.0
        sasa = atom_sasa(self.xyz, self.elem, only=only)
        tot = np.bincount(self.atom_res, weights=sasa, minlength=len(self.keys))
        self.rel_sasa = np.clip(tot / np.array([MAX_ASA.get(a, 200.0) for a in self.aa]), 0, 1)
        self.ss = self._secondary_structure()
        self._seq = {}

    def _secondary_structure(self):
        """Approximate 3-state SS (0 helix, 1 strand, 2 coil) from phi/psi."""
        ss = np.full(len(self.keys), 2)
        for i in range(1, len(self.keys) - 1):
            a, b, c = self.bb[i - 1], self.bb[i], self.bb[i + 1]
            if "C" not in a or not all(k in b for k in ("N", "CA", "C")) or "N" not in c:
                continue
            if self.keys[i - 1][0] != self.keys[i][0] or self.keys[i + 1][0] != self.keys[i][0]:
                continue
            if np.linalg.norm(a["C"] - b["N"]) > 2.0 or np.linalg.norm(b["C"] - c["N"]) > 2.0:
                continue
            phi = dihedral(a["C"], b["N"], b["CA"], b["C"])
            psi = dihedral(b["N"], b["CA"], b["C"], c["N"])
            if -100 < phi < -30 and -80 < psi < -5:
                ss[i] = 0
            elif phi < -45 and (psi > 90 or psi < -170):
                ss[i] = 1
        return ss

    def chain_members(self, chain):
        """Node indices of a chain's residues, in file order (no insertion codes)."""
        if chain not in self._seq:
            self._seq[chain] = [i for i, k in enumerate(self.keys) if k[0] == chain and k[2] == ""]
        return self._seq[chain]

    def find_mutated(self, chain_field, resnum):
        """Node index of the mutated residue, plus its copies in homo-oligomers.

        Chains are aligned by sequence (not by residue number), because chain B
        is often numbered 101-199 in dimers such as HIV protease.
        """
        chains = [c for c in re.split(r"[,; ]+", str(chain_field)) if c and c != "nan"]
        primary = None
        for ch in chains or sorted({k[0] for k in self.keys}):
            if (ch, int(resnum)) in self.index:
                primary = self.index[(ch, int(resnum))]
                break
        if primary is None:
            return []
        out, ch0 = [primary], self.keys[primary][0]
        m0 = self.chain_members(ch0)
        aa0 = [self.aa[i] for i in m0]
        pos0 = m0.index(primary)
        for ch in sorted({k[0] for k in self.keys} - {ch0}):
            m1 = self.chain_members(ch)
            aa1 = [self.aa[i] for i in m1]
            best = (0.0, 0)
            for off in range(-10, 11):                      # ungapped alignment, small offsets
                pairs = [(i, i + off) for i in range(len(aa0)) if 0 <= i + off < len(aa1)]
                if len(pairs) < 20:
                    continue
                ident = float(np.mean([aa0[i] == aa1[j] for i, j in pairs]))
                if ident > best[0]:
                    best = (ident, off)
            j = pos0 + best[1]
            if best[0] >= 0.9 and 0 <= j < len(m1) and aa1[j] == aa0[pos0]:
                out.append(m1[j])
        return out


# ============================================================ ligand
def build_ligand_mol(atom_lines, smiles):
    """RDKit mol from PDB ligand atoms. Returns (mol, bond_orders_known, how)."""
    rw = Chem.RWMol()
    for line, _ in atom_lines:
        name = line[12:16].strip()
        elem = (line[76:78].strip() or name.lstrip("0123456789")[:1]).capitalize()
        try:
            rw.AddAtom(Chem.Atom(elem))
        except Exception:
            return None, False, "bad_element"
    mol = rw.GetMol()
    conf = Chem.Conformer(len(atom_lines))
    for i, (_, xyz) in enumerate(atom_lines):
        conf.SetAtomPosition(i, xyz)
    mol.AddConformer(conf)
    try:
        rdDetermineBonds.DetermineConnectivity(mol)
    except Exception:
        return None, False, "connectivity_fail"
    tpl = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if tpl is not None and tpl.GetNumHeavyAtoms() == mol.GetNumAtoms():
        try:
            return AllChem.AssignBondOrdersFromTemplate(tpl, mol), True, "template"
        except Exception:
            pass
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    return mol, False, "connectivity_only"


def load_sdf_ligand(path):
    """Ligand from a PDBbind SDF. Returns (mol, bond_orders_known, xyz) or (None, False, reason)."""
    try:
        sup = Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True)
        mol = sup[0] if len(sup) else None
        known = mol is not None
        if mol is None:                                   # fall back to unsanitised read
            sup = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
            mol = sup[0] if len(sup) else None
            if mol is None:
                return None, False, "sdf_unreadable"
            mol = Chem.RemoveHs(mol, sanitize=False)
            mol.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol)
    except Exception:
        return None, False, "sdf_error"
    if mol.GetNumAtoms() == 0 or mol.GetNumConformers() == 0:
        return None, False, "sdf_no_coords"
    return mol, known, mol.GetConformer().GetPositions()


def ligand_features(mol, known):
    x = []
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        e = np.zeros(10)
        e[LIG_ELEMS.index(sym) if sym in LIG_ELEMS else 9] = 1
        h = np.zeros(4)
        hyb = a.GetHybridization() if known else None
        h[HYB.index(hyb) if hyb in HYB else 3] = 1
        n_h = a.GetTotalNumHs() if known else 0
        polar = sym in ("N", "O")
        donor = float(polar and (n_h > 0 if known else True))
        acceptor = float(polar and a.GetFormalCharge() <= 0)
        hydrophobic = float(sym == "C" and all(n.GetSymbol() == "C" for n in a.GetNeighbors()))
        x.append(np.concatenate([e, [a.GetDegree() / 4, a.GetFormalCharge(),
                                      float(a.GetIsAromatic()), a.IsInRing() * 1.0, n_h / 3,
                                      donor, acceptor, hydrophobic], h]))
    return np.array(x, dtype=np.float32)


def ligand_edges(mol, known):
    idx, attr = [], []
    for b in mol.GetBonds():
        bt = b.GetBondType()
        f = [float(bt == t) for t in BT] + [0.0 if known else 1.0,
                                           float(b.GetIsConjugated()), float(b.IsInRing())]
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        idx += [(i, j), (j, i)]
        attr += [f, f]
    ei = np.array(idx, dtype=np.int64).T if idx else np.zeros((2, 0), np.int64)
    ea = np.array(attr, dtype=np.float32) if attr else np.zeros((0, BOND_DIM), np.float32)
    return ei, ea


# ============================================================ residues
def residue_features(prot, sel, mutated, min_d, mut):
    """Node feature matrix for the selected residues (RES_DIM columns)."""
    rows = []
    for ri in sel:
        flagged = ri in mutated
        aa = mut["wt_aa"] if (flagged and mut) else prot.aa[ri]
        oh = np.zeros(21)
        oh[AA_IDX.get(aa, 20)] = 1
        ss = np.zeros(3)
        ss[prot.ss[ri]] = 1
        props = [KD.get(aa, 0) / 4.5, VOL.get(aa, 130) / 230, CHG.get(aa, 0),
                 float(aa in AROMATIC), float(aa in POLAR)]
        mvec = np.zeros(23)
        if flagged and mut and mut["wt_aa"] in AA_IDX and mut["mt_aa"] in AA_IDX:
            w, m = mut["wt_aa"], mut["mt_aa"]
            mvec[AA_IDX[m]] = 1
            mvec[20:] = [(KD[m] - KD[w]) / 9, (VOL[m] - VOL[w]) / 170, (CHG[m] - CHG[w]) / 2]
        rows.append(np.concatenate([oh, [prot.rel_sasa[ri]], ss, props,
                                    [min(min_d[ri] / 10, 2.0)], [float(flagged)], mvec]))
    return np.array(rows, dtype=np.float32)


# ============================================================ main builder
def build_graph(prot, lig_code, smiles, mutation=None):
    """Build the three graphs. `mutation` = dict(chain, resnum, wt_aa, mt_aa) or None.

    Returns (graph dict of NumPy arrays, info dict) or (None, {"error": reason}).
    """
    mutated_all = prot.find_mutated(mutation["chain"], mutation["resnum"]) if mutation else []
    if mutation and not mutated_all:
        return None, {"error": "mutated_residue_not_found"}

    copies = [(k, v) for k, v in prot.het.items() if k[0] == str(lig_code).strip().upper()]
    if not copies:
        return None, {"error": "ligand_missing"}
    if mutated_all:
        mxyz = prot.xyz[np.isin(prot.atom_res, mutated_all)]
        copies.sort(key=lambda kv: cdist(mxyz, np.array([x for _, x in kv[1]])).min())
    else:
        copies.sort(key=lambda kv: -len(kv[1]))
    _, atoms = copies[0]
    mol, known, how = build_ligand_mol(atoms, smiles)
    if mol is None:
        return None, {"error": how}
    lig_xyz = np.array([x for _, x in atoms])
    return build_graph_from_mol(prot, mol, known, how, lig_xyz, mutated_all, mutation, len(copies))


def build_graph_from_mol(prot, mol, known, how, lig_xyz, mutated_all=(), mutation=None, n_copies=1):
    """Shared core: protein + ligand mol -> the three graphs (see build_graph)."""
    mutated_all = list(mutated_all)

    # distance of every residue to the ligand
    d_atom = cKDTree(lig_xyz).query(prot.xyz)[0]
    min_d = np.full(len(prot.keys), np.inf)
    np.minimum.at(min_d, prot.atom_res, d_atom)

    # Flag only the copies of the mutation that touch this ligand's pocket; if none do,
    # keep the specified residue and add its neighbourhood so its context is not lost.
    near = [m for m in mutated_all if min_d[m] <= POCKET_CUTOFF]
    mutated = near if near else mutated_all[:1]
    sel = set(np.where(min_d <= POCKET_CUTOFF)[0]) | set(mutated)
    if not near:
        for m in mutated:
            sel |= set(np.where(np.linalg.norm(prot.ca - prot.ca[m], axis=1) <= RR_CUTOFF)[0])
    sel = sorted(sel)
    pos_of = {ri: n for n, ri in enumerate(sel)}
    mut_nodes = [pos_of[m] for m in mutated]

    # protein graph
    ca = prot.ca[sel]
    dm = cdist(ca, ca)
    ii, jj = np.where((dm <= RR_CUTOFF) & ~np.eye(len(sel), dtype=bool))
    adj = np.array([float(prot.keys[sel[i]][0] == prot.keys[sel[j]][0]
                          and abs(prot.keys[sel[i]][1] - prot.keys[sel[j]][1]) == 1)
                    for i, j in zip(ii, jj)], dtype=np.float32)
    rr_attr = np.c_[dm[ii, jj] / RR_CUTOFF, adj].astype(np.float32)

    # ligand graph
    lig_x = ligand_features(mol, known)
    lb_idx, lb_attr = ligand_edges(mol, known)
    lig_charge = np.array([a.GetFormalCharge() for a in mol.GetAtoms()])

    # interaction graph
    tree = cKDTree(lig_xyz)
    contacts = {}
    for n, ri in enumerate(sel):
        rn = prot.resnames[ri]
        for pa in range(prot.start[ri], prot.end[ri]):
            pe, pname = prot.elem[pa], prot.name[pa]
            for la in tree.query_ball_point(prot.xyz[pa], CONTACT_CUTOFF):
                d = float(np.linalg.norm(prot.xyz[pa] - lig_xyz[la]))
                le = mol.GetAtomWithIdx(la).GetSymbol()
                hb = float(pe in ("N", "O") and le in ("N", "O") and d <= HBOND_CUTOFF)
                ion = float(known and IONIC.get((rn, pname), 0) * lig_charge[la] < 0)
                hyd = float(pe == "C" and le == "C")
                c = contacts.setdefault((n, la), [CONTACT_CUTOFF, 0.0, 0.0, 0.0])
                c[0] = min(c[0], d)
                c[1], c[2], c[3] = max(c[1], hb), max(c[2], ion), max(c[3], hyd)
    keys = sorted(contacts)
    ct_idx = np.array(keys, dtype=np.int64).T if keys else np.zeros((2, 0), np.int64)
    ct_attr = np.array([[contacts[k][0] / CONTACT_CUTOFF, *contacts[k][1:],
                         float(not any(contacts[k][1:]))] for k in keys],
                       dtype=np.float32).reshape(-1, CONTACT_DIM)

    # can mutation information reach the ligand through the combined graph?
    n_res_, n_at = len(sel), mol.GetNumAtoms()
    src = np.concatenate([ii, lb_idx[0] + n_res_, ct_idx[0]])
    dst = np.concatenate([jj, lb_idx[1] + n_res_, ct_idx[1] + n_res_])
    ncomp, lab = connected_components(
        coo_matrix((np.ones(len(src)), (src, dst)), shape=(n_res_ + n_at,) * 2), directed=False)
    lig_labels = set(lab[n_res_:].tolist())
    mut_connected = bool(mut_nodes and any(lab[m] in lig_labels for m in mut_nodes))

    g = {
        "res_x": residue_features(prot, sel, mutated, min_d, mutation),
        "res_pos": ca.astype(np.float32),
        "rr_index": np.array([ii, jj], dtype=np.int64),
        "rr_attr": rr_attr,
        "atom_x": lig_x,
        "atom_pos": lig_xyz.astype(np.float32),
        "bond_index": lb_idx, "bond_attr": lb_attr,
        "contact_index": ct_idx, "contact_attr": ct_attr,
        "mut_nodes": np.array(mut_nodes, dtype=np.int64),
    }
    info = {
        "n_res": len(sel), "n_atoms": mol.GetNumAtoms(), "n_rr_edges": rr_attr.shape[0],
        "n_contacts": ct_attr.shape[0], "n_hbond": int(ct_attr[:, 1].sum()),
        "n_ionic": int(ct_attr[:, 2].sum()), "n_hydrophobic": int(ct_attr[:, 3].sum()),
        "ligand_bonds": how, "bond_orders_known": known, "ligand_copies": n_copies,
        "n_mutated_nodes": len(mut_nodes),
        "mut_dist_to_ligand": float(min_d[mutated].min()) if mutated else np.nan,
        "mut_in_pocket": bool(near),
        "n_components": int(ncomp), "mut_connected": mut_connected,
    }
    return g, info


def to_hetero(g, y=None, **meta):
    """NumPy graph dict -> PyTorch Geometric HeteroData."""
    import torch
    from torch_geometric.data import HeteroData

    t = torch.from_numpy
    d = HeteroData()
    d["residue"].x, d["residue"].pos = t(g["res_x"]), t(g["res_pos"])
    d["atom"].x, d["atom"].pos = t(g["atom_x"]), t(g["atom_pos"])
    d["residue", "near", "residue"].edge_index = t(g["rr_index"])
    d["residue", "near", "residue"].edge_attr = t(g["rr_attr"])
    d["atom", "bond", "atom"].edge_index = t(g["bond_index"])
    d["atom", "bond", "atom"].edge_attr = t(g["bond_attr"])
    d["residue", "contacts", "atom"].edge_index = t(g["contact_index"])
    d["residue", "contacts", "atom"].edge_attr = t(g["contact_attr"])
    d["atom", "rev_contacts", "residue"].edge_index = t(np.ascontiguousarray(g["contact_index"][::-1]))
    d["atom", "rev_contacts", "residue"].edge_attr = t(g["contact_attr"])
    d.mut_index = t(g["mut_nodes"])
    if y is not None:
        d.y = torch.tensor([float(y)], dtype=torch.float32)
    for k, v in meta.items():
        setattr(d, k, v)
    return d