# 🧬 Explainable Graph Neural Networks (GNNs) for Mutation-Induced Drug-Target Affinity Change

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15%20(CPU)-EE4C2C?logo=pytorch&logoColor=white)
![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.8-3C2179)
![RDKit](https://img.shields.io/badge/RDKit-2026.09-green)
![Status](https://img.shields.io/badge/status-research%20project-blue)

Project that predicts how a **point mutation changes protein–drug binding affinity (ΔΔG)** from three graphs, and explains the prediction at residue level. It is built around a **leakage-controlled evaluation**, which turned out to be the most important part of the work.

---

## 🧪 What it does

- **Builds three graphs per complex**: a protein residue graph (pocket + mutated residue), a ligand atom graph (RDKit) and a typed residue–atom interaction graph (hydrogen bond, ionic, hydrophobic, other).
- **Multi-graph GNN** (GCN → GATv2 layers, cross-attention over contacts) with a mutation-aware readout, trained in two stages: PDBbind pre-training (absolute pAffinity) and Platinum fine-tuning (ΔΔG).
- **Baselines** (gradient boosting, random forest, wild-type-affinity models) evaluated on the *same* folds.
- **Homology-aware folds**: sequences are clustered (~40% identity) so no close relative of a test protein is in training.
- **Explainability**: attention weights, GNNExplainer, in-silico alanine scanning and saturation mutagenesis, each compared with simple chemistry controls.
- **Honest statistics**: confidence intervals by resampling whole proteins, a mean-predictor reference, and within-complex correlation to isolate mutation-level skill.

ΔΔG is defined as `RT · ln(K_mut / K_wt)` at 298.15 K, so **positive = the mutation weakens binding**.

---

## 🔬 Key findings

| 🧐 Finding | 📈 Evidence |
|---|---|
| **Evaluation design dominates the result** | Same pipeline: Pearson **0.61** on a random split, **0.21** with UniProt-grouped CV, **0.11** with homology-aware CV |
| **UniProt grouping leaks homologs** | 256 of 748 rows (**34%**) sit in homology clusters spanning several UniProt ids (HIV-1 protease appears under 9 ids) |
| **GNN ≈ no skill under strict folds** | Pearson 0.03–0.04 (CI includes 0); tree models on descriptors reach 0.12, AUROC (ΔΔG > 1) 0.59 |
| **PDBbind pre-training transfers negatively** | Pre-training itself works (validation Pearson 0.72, random split), but fine-tuned models are no better than from scratch (0.10 vs 0.14) |
| **The robust signal is the wild-type affinity** | A one-feature **linear model on log K_wt** reaches Pearson 0.29 and AUROC 0.68, matching the full model (0.35 / 0.68). This follows from ΔΔG containing K_wt by definition |
| **A predicted wild-type affinity does not substitute for the measured one** | Stage-1 prediction Pearson 0.54, but adding it gives no gain (Pearson 0.12) |
| **Explanations recover chemistry, not resistance knowledge** | HIV-1 protease / darunavir: model AUROC 0.85 on literature resistance positions, but *wild-type hydrophobicity alone* scores **0.95** |



| Model | Pearson [95% CI] | Within-complex r | AUROC (ΔΔG > 1) |
|---|---|---|---|
| GNN, mutation-centred readout | 0.043 [-0.07, 0.13] | 0.033 | 0.546 |
| GNN, regularised | 0.031 [-0.06, 0.11] | 0.095 | 0.570 |
| Gradient boosting, descriptors | 0.120 [-0.01, 0.21] | 0.139 | 0.571 |
| Random forest, descriptors | 0.119 [-0.04, 0.23] | 0.188 | 0.594 |
| Ensemble of the four | 0.114 [-0.02, 0.21] | 0.147 | 0.588 |
| K_wt only (linear) | 0.285 [0.19, 0.39] | 0.154 | 0.680 |
| Descriptors + measured K_wt (GB) | 0.352 [0.23, 0.44] | 0.176 | 0.681 |
| Descriptors + predicted wild-type pK (GB) | 0.119 [-0.01, 0.22] | 0.104 | 0.567 |

A model that always predicts the training mean has RMSE 1.400; only the K_wt models beat it clearly (1.32–1.34).




---

## 🧭 Pipeline

```mermaid
flowchart LR
    A[📥 Raw data<br/>Platinum · PDBbind · PSnpBind] --> B[🏷️ Labels and QC<br/>ΔΔG, structure checks]
    B --> C[🧱 Graph builders<br/>protein · ligand · interaction]
    C --> D[🧠 Multi-graph GNN<br/>pre-train → fine-tune]
    C --> G[🌲 GB / RF baselines]
    D --> E[📏 Strict evaluation<br/>homology folds + controls]
    G --> E
    D --> F[🔍 Explanations<br/>attention · GNNExplainer · scans]
```

---

## 📁 Repository structure

```text
Mutaffinity-gnn/
├── data/                     # git-ignored: raw/, interim/, processed/
├── results/                  # figures, predictions, checkpoints (checkpoints ignored)
├── scripts/                  # check_env.py, check_pdbbind.py
├── src/
│   ├── data/
│   │   ├── build_labels.py            # PDBbind + Platinum labels, ΔΔG
│   │   ├── make_splits.py             # random / UniProt-grouped / CV folds
│   │   ├── check_platinum_structures.py  # numbering, ligand, pocket QC
│   │   ├── make_homology_folds.py     # sequence-homology clusters and folds
│   │   └── parse_psnpbind.py          # streams Vina scores from the archives
│   ├── graphs/
│   │   ├── featurize.py               # the three graphs (core)
│   │   ├── build_platinum.py          # Platinum graphs (+ --example plot)
│   │   └── build_pdbbind.py           # PDBbind graphs (multiprocess)
│   ├── models/
│   │   └── mutaffinity.py             # multi-graph GCN/GATv2 network
│   ├── training/
│   │   ├── pretrain.py                # PDBbind pAffinity pre-training
│   │   ├── train_ddg.py               # ΔΔG training, CV, final model
│   │   ├── baseline_gbm.py            # GB / RF baselines (+ K_wt variants)
│   │   ├── predict_wt_affinity.py     # stage-1 wild-type affinity predictor
│   │   ├── cv_suite.py                # run variants, one comparison table
│   │   └── common.py
│   ├── evaluation/
│   │   └── analyze_cv.py              # CIs, within-complex r, AUROC, ensemble
│   └── explain/
│       └── explain_complex.py         # attention, GNNExplainer, scans, controls
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Fahad1110136/Mutaffinity-gnn.git
cd Mutaffinity-gnn
python -m venv venv
# Windows: venv\Scripts\activate      Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py
```

- Everything runs on a **CPU-only** laptop. Tested with Python 3.14, PyTorch 2.15 (CPU), PyTorch Geometric 2.8.1, RDKit 2026.09 and Biopython 1.88.
- A harmless `torch.jit` warning appears on Python 3.14. If you hit odd PyTorch/PyG errors, use a Python 3.11 or 3.12 environment.
- For a NVIDIA GPU, install the matching PyTorch build first (see pytorch.org), then the rest.

---

## 📥 Data

The datasets are **not** in the repository (size and licences). Download them into `data/raw/`:

| 📦 Dataset | 🔗 Source | 📂 Put it in |
|---|---|---|
| **PDBbind v2020R1** | Free account at the PDBbind website. Download *Index files* and *Protein-ligand complex structures* (3.1 GB) | `data/raw/pdbbind/index/` and `data/raw/pdbbind/complexes/P-L/` |
| **PSnpBind** | Zenodo record `10.5281/zenodo.5112334`, file `PSnpBind-Dataset.tar` (1.1 GB). Extract the outer tar only; keep the 26 `*.tar.gz` | `data/raw/psnpbind/` |
| **Platinum** | `biosig.lab.uq.edu.au/platinum/data`: the single CSV (`platinum_flat_file.csv`) and the processed PDB archive | `data/raw/platinum/` and `data/raw/platinum/structures/` |

PSnpBind is parsed and characterised but **not used** to train the final models (see [Limitations](#️-limitations)).

---

## 🚀 Running the pipeline

Run from the project root. Steps marked 🔹 are optional.

```bash
# 1️⃣ Labels, ΔΔG and splits
python src/data/build_labels.py
python src/data/make_splits.py

# 2️⃣ Structure QC, then the Platinum graphs (about 4 minutes)
python src/data/check_platinum_structures.py
python src/graphs/build_platinum.py                  # try: --example 2IEN --plot

# 3️⃣ Homology-aware folds (the strict evaluation)
python src/data/make_homology_folds.py

# 4️⃣ Baselines and the GNN under strict folds
python src/training/baseline_gbm.py --folds homology
python src/training/baseline_gbm.py --folds homology --wt-only      # K_wt-only ablation
python src/training/cv_suite.py --folds homology --only gnn_mut gnn_mut_reg

# 5️⃣ Statistics, confidence intervals, ensemble, figure
python src/evaluation/analyze_cv.py --folds homology

# 🔹 Pre-training on PDBbind (about 12 minutes to build graphs, 20-40 to train)
python src/graphs/build_pdbbind.py
python src/training/pretrain.py
python src/training/predict_wt_affinity.py
python src/training/baseline_gbm.py --folds homology --wt-pred

# 🔹 PSnpBind scores (streams the archives, no extraction needed)
python src/data/parse_psnpbind.py
```

Useful flags: `train_ddg.py --overfit 10` (sanity check: must reach ~0 error), `--readout mut` (mutation-centred head), `--pretrained <checkpoint>`, `--folds homology`.

All runs are **deterministic** (fixed seeds); re-running reproduces the reported numbers.

---

## 🔍 Explaining a prediction

Train a model that has **never seen the protein family** you explain (here, all HIV-1 protease), then explain one complex:

```bash
python src/training/train_ddg.py --final --readout mut --exclude-protein "protease"

python src/explain/explain_complex.py \
    --ckpt results/checkpoints/ddg_scratch_mut_final_without_protease.pt \
    --row 0 --validate --known 11 32 33 47 50 54 73 74 76 84 89
```

You get four views of the same model, written to `results/explain/<pdb>_<mutation>/`:

| 🔎 View | 💡 What it shows |
|---|---|
|  **Attention** | how strongly ligand atoms and the mutated residue attend to each residue |
|  **GNNExplainer** | the smallest subgraph (residues and contacts) that preserves the prediction |
|  **Alanine scan** | predicted ΔΔG of mutating each pocket residue to Ala |
|  **Saturation scan** | predicted ΔΔG of all 19 substitutions at every pocket residue (heat map) |

Manual mode works for any structure in `data/raw/platinum/structures`:

```bash
python src/explain/explain_complex.py --ckpt <checkpoint> --pdb 2IEN --ligand 017 \
    --smiles "<ligand SMILES>" --chain A --mutation I84V
```

> 💬 Explanations describe what **the model** uses. For a weak model they should be read together with the controls and the agreement table the script prints.

---

## 📏 Evaluation protocols

|  Regime | How folds are made | Use it for |
|---|---|---|
|  Random split | rows shuffled | an optimistic upper bound; comparable to literature random-CV numbers |
|  UniProt-grouped CV | whole UniProt ids held out | weaker; still leaks homologs |
|  Homology-aware CV | whole sequence clusters (normalised BLOSUM62 score ≥ 0.25, about 40% identity) held out | the honest estimate for new protein families |

Metrics: pooled Pearson/Spearman and RMSE against a **mean predictor**; within-protein and **within-complex** correlation (mutation-level ranking); AUROC for flagging ΔΔG > 0.5 and > 1.0 kcal/mol; **95% confidence intervals from bootstrapping proteins**.

---

## ⚠️ Limitations

- **Small data**: 748 mutations in 103 homology clusters; differences of about 0.05 in correlation are not meaningful.
- **PDBbind still contains homologs** of some Platinum proteins (only identical PDB codes were excluded), so stage-1 skill is partly transfer from related complexes.
- **Heuristics**: the homology threshold, geometric contact typing (instead of Arpeggio) and φ/ψ-based secondary structure are approximations. No structural relaxation of the mutant is modelled.
- **No protein language-model features** (ProtT5/ESM), because no GPU was available.
- **K_wt is part of the target definition**: using it assumes the wild-type affinity of the complex is known.
- **Kinase scenario not validated**: Platinum has one usable ABL1 mutation, so the case study uses HIV-1 protease and darunavir.
- One random seed per configuration (results are reproducible, but seed-to-seed variation was not measured). The ensemble's membership was fixed after viewing the first results.


---

## 📚 References

1. Ammar A. *et al.* **PSnpBind-ML**: predicting the effect of binding site mutations on protein–ligand binding affinity. *J Cheminform* 2023; 15:31. doi:10.1186/s13321-023-00701-3
2. Ammar A. *et al.* **PSnpBind**: a database of mutated binding site protein–ligand complexes. *J Cheminform* 2022. doi:10.1186/s13321-021-00573-5
3. Zhou Y., Myung Y., de Sá A. G. C., Ascher D. B. Transfer learning across molecular graphs for predicting protein–ligand affinities and their changes upon mutations (**DDMuffin**). *bioRxiv* 2025. doi:10.1101/2025.07.19.665665
4. Pires D. E. V., Ascher D. B. **mCSM-lig**: quantifying the effects of mutations on protein–small molecule affinity in genetic disease and emergence of drug resistance. *Sci Rep* 2016; 6:29575. doi:10.1038/srep29575
5. **Platinum**: a database of experimentally measured effects of mutations on structurally defined protein–ligand complexes. *Nucleic Acids Res* 2015. doi:10.1093/nar/gku966
6. Ying R. *et al.* GNNExplainer: generating explanations for graph neural networks. *NeurIPS* 2019.
7. Fey M., Lenssen J. E. Fast graph representation learning with PyTorch Geometric. *ICLR Workshop* 2019.

---

## 📄 License

See the [`LICENSE`](LICENSE) file. The datasets keep their own licences and terms of use; please cite them if you use them.
