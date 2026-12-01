# ASMSG Project: Complete Technical Methodology & Benchmark Report

**Project:** Adaptive Self-Supervised Multimodal Graph Learning for ncRNA–Disease Association Prediction  
**Baseline Comparison:** ASMSG (Ours) vs. SSCLMD (2023)

---

## Table of Contents

1. [Executive Summary & Motivation](#1-executive-summary--motivation)
2. [Multimodal Heterogeneous Graph Construction](#2-multimodal-heterogeneous-graph-construction)
3. [ASMSG Model Architecture](#3-asmsg-model-architecture)
4. [Baseline Model: SSCLMD & Fair Alignment Protocol](#4-baseline-model-ssclmd--fair-alignment-protocol)
5. [Leakage-Free Evaluation Regimes](#5-leakage-free-evaluation-regimes)
6. [Verified Empirical Results](#6-verified-empirical-results)
7. [Planned v2 Methodological Extensions](#7-planned-v2-methodological-extensions)

---

## 1. Executive Summary & Motivation

Existing link-prediction frameworks such as **SSCLMD** rely heavily on Gaussian Interaction Profile Kernel (GIPK) similarity computed from known association matrices. While GIPK performs strongly when every RNA and disease already appears in the training graph (**transductive setting**), it suffers a fundamental limitation in real-world discovery (**inductive cold-start**): when a newly discovered RNA or orphan disease has **zero** known links, its GIPK profile collapses, degrading predictive generalization.

**ASMSG** addresses this limitation by combining:
1. **Pretrained Multimodal Foundation Features**: **RNA-FM** (`640d`) sequence representations for RNAs and **ChemBERTa-2** (`384d`) molecular representations for auxiliary drugs, alongside disease node features (`128d`).
2. **Heterogeneous Multi-Relational Message Passing**: Jointly modeling RNA–Disease associations and RNA–Drug targeting relationships via PyTorch Geometric `HeteroConv` (`SAGEConv`).
3. **Adaptive Edge-Denoising Contrastive Learning**: Replacing blind random graph perturbations with a learned MLP edge gate trained under a joint BCE + InfoNCE + Margin Triplet objective.
4. **Attention-Gated Cross-Modal Fusion**: Aligning RNA and Disease latent representations via Multi-Head Attention and a learned sigmoid feature gate before link prediction.

---

## 2. Multimodal Heterogeneous Graph Construction

The shared benchmark graph (`asmsg/features/asmsg_hetero_graph.pt`) contains:

| Entity / Relation | Count | Feature / Edge Details |
| :--- | :---: | :--- |
| **RNA Nodes** | **1,203** | `640`-dim **RNA-FM** embeddings |
| **Disease Nodes** | **2,560** | `128`-dim disease feature embeddings |
| **Drug Nodes** | **1,354** | `384`-dim **ChemBERTa-2** SMILES embeddings |
| **RNA–Disease Positives** | **25,250** | Unique verified associations (`MDA.edgelist`) |
| **RNA–Disease Negatives** | **100,000** | Sampled non-associated candidate pairs (`no_MDA.edgelist`), balanced 1:1 (`25,250` negatives) during CV |
| **RNA–Drug Auxiliary Edges** | Included | Bidirectional `("rna", "targets", "drug")` & `("drug", "rev_targets", "rna")` |

To benchmark **SSCLMD** on the exact same dataset (`ssclmd/prepare_asmsg_dataset.py`), we export the binary adjacency matrix (`mi_dis_association_asmsg.txt`), balanced edgelists, and `22`-NN cosine attribute graphs (`mi_att_graph.txt`, `dis_att_graph.txt`).

---

## 3. ASMSG Model Architecture (`asmsg/asmsg_model.py`)

### 3.1 Modality-Specific Input Projection
Each node type $t \in \{\text{rna}, \text{disease}, \text{drug}\}$ is projected into a shared latent space of dimension $d = 128$:
$$\mathbf{h}_v^{(0)} = \text{ReLU}\!\left(\mathbf{W}_t \mathbf{x}_v + \mathbf{b}_t\right)$$

### 3.2 Dual-View Heterogeneous GraphSAGE Encoder
Two structural views are encoded through a 2-layer `HeteroConv` (`SAGEConv` with mean aggregation):
- **Primary View**: Full training heterogeneous graph ($\mathbf{Z}^{(1)}$).
- **Adaptive Denoised View**: Node features undergo stochastic dropout ($p = 0.2$), and each relation edge $(u, v)$ is filtered by the **AdaptiveEdgeDenoiser** MLP:
  $$p_{uv} = \sigma\!\left(\mathbf{W}_2 \, \text{ReLU}(\mathbf{W}_1 [\mathbf{h}_u \,||\, \mathbf{h}_v] + \mathbf{b}_1) + b_2\right), \quad \text{keep if } p_{uv} > 0.5$$

Because `SAGEConv` computes $\mathbf{W}_{\text{self}}\mathbf{h}_v + \mathbf{W}_{\text{neigh}}\text{mean}(\mathcal{N}(v))$, isolated cold-start nodes with zero neighbors still retain meaningful foundation representations via their self-projection path.

### 3.3 Attention-Gated Multimodal Fusion & Link Predictor
Given final RNA embedding $\mathbf{z}_r$ and Disease embedding $\mathbf{z}_d$:
1. Stack $[\mathbf{z}_r, \mathbf{z}_d] \in \mathbb{R}^{B \times 2 \times d}$ and apply 4-head Multi-Head Attention ($\mathbf{A}$).
2. Compute a learned feature gate $\mathbf{g} = \sigma(\mathbf{W}_g [\mathbf{z}_r \,||\, \mathbf{z}_d] + \mathbf{b}_g)$.
3. Fuse: $\mathbf{z}_{\text{fused}} = \mathbf{g} \odot \text{mean}(\mathbf{A})$ and predict $\hat{y} = \sigma(\text{MLP}(\mathbf{z}_{\text{fused}}))$.

### 3.4 Joint Multi-Task Loss
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\hat{y}, y) + \lambda_1 \mathcal{L}_{\text{InfoNCE}}(\mathbf{Z}_{\text{rna}}^{(1)}, \mathbf{Z}_{\text{rna}}^{(2)}) + \lambda_2 \mathcal{L}_{\text{Triplet}}(\mathbf{z}_r, \mathbf{z}_d^+, \mathbf{z}_d^-)$$
with $\tau = 0.5$, margin $= 1.0$, $\lambda_1 = 0.1$, $\lambda_2 = 0.05$, Adam (`lr=1e-3`, `weight_decay=1e-5`, 80 epochs).

---

## 4. Baseline Model: SSCLMD & Fair Alignment Protocol

**SSCLMD** (`ssclmd/`) constructs two homogeneous/heterogeneous views:
1. **Structure Graph ($G_s$)**: Combines training RNA–Disease associations with thresholded **GIPK** similarity matrices ($\theta = 0.5$).
2. **Feature Attribute Graph ($G_f$)**: Built from `22`-NN cosine attribute similarity graphs (`mi_att_graph.txt`, `dis_att_graph.txt`).

To ensure exact fairness:
- **Identical Splits**: Both `train_asmsg_cv.py` and `ssclmd/data_preprocess.py` shuffle positives and negatives with `seed = 0` and apply the same `KFold(n_splits=5)`.
- **Large-Graph Memory Optimization**: `ssclmd/train.py` converts edge indices to sparse CSR tensors (`to_torch_csr_tensor`) so PyTorch Geometric executes SpMM without out-of-memory errors.
- **No Cold-Start Leakage**: In `cold_start_benchmark.py`, SSCLMD's GIPK matrices are recomputed strictly from the training fold matrix (`train_data` positives only), and ASMSG removes RNA–Drug edges for unseen test RNAs.

---

## 5. Leakage-Free Evaluation Regimes

We evaluate both models across two complementary regimes:
1. **Transductive 5-Fold CV (`S-S`)**: Random 80/20 edge split across all `25,250` positive + `25,250` negative pairs. Test nodes remain present in the training graph via their other edges.
2. **Inductive Cold-Start (`seed = 42`, `cold_start_benchmark.py`)**:
   - **U-S (Unseen RNA, Seen Disease)**: 20% of RNAs (`241` RNAs) held out completely (`40,929` train pairs / `9,571` test pairs).
   - **S-U (Seen RNA, Unseen Disease)**: 20% of Diseases (`512` Diseases) held out completely (`40,464` train pairs / `10,036` test pairs).
   - **U-U (Dual Cold-Start)**: Both held-out RNAs and held-out Diseases are unseen (`32,781` train pairs / `1,888` test pairs).

---

## 6. Verified Empirical Results (`dataset_asmsg` MDA, 80 Epochs)

### 6.1 Transductive 5-Fold Cross-Validation
| Model | Mean AUROC | Mean AUPRC | Mean F1 |
| :--- | :---: | :---: | :---: |
| **SSCLMD** | **0.9761 ± 0.0016** | **0.9753 ± 0.0021** | **0.9211 ± 0.0028** |
| **ASMSG** | 0.9606 ± 0.0051 | 0.9603 ± 0.0038 | 0.8986 ± 0.0039 |

### 6.2 Inductive Cold-Start Benchmark
| Scenario | Model | AUROC | AUPRC | F1 |
| :--- | :--- | :---: | :---: | :---: |
| **U-S** *(Unseen RNA)* | SSCLMD | **0.8605** | 0.8499 | **0.2583** |
| | ASMSG | 0.8544 | **0.8526** | 0.0000 |
| **S-U** *(Unseen Disease)* | SSCLMD | **0.9155** | **0.8870** | 0.1244 |
| | ASMSG | 0.8502 | 0.8204 | **0.1466** |
| **U-U** *(Dual Cold-Start)* | SSCLMD | 0.3950 | 0.3860 | 0.0000 |
| | ASMSG | **0.6963** | **0.6646** | 0.0000 |

### 6.3 Methodological Interpretation
1. **Why SSCLMD leads in transductive `S-S` (`0.9761` vs `0.9606`)**: GIPK directly encodes shared neighborhood overlap across known pairs, which gives strong local correlation signals when nodes are already well-connected in the training graph.
2. **Why ASMSG dominates Dual Cold-Start `U-U` (`0.6963` vs `0.3950`)**: When both RNA and disease have zero training associations, SSCLMD's GIPK vector is empty and predictions fall below random chance (`0.3950`). ASMSG relies on biological foundation representations (RNA-FM + multimodal features) to preserve strong ranking capability (`+0.3013` AUROC, `+0.2786` AUPRC) without prior graph edges.

---

## 7. Planned v2 Methodological Extensions

The multi-biotype data curation architecture in the archive (`ASMSG-feature-asmsg-v2`) outlines future extensions to scale beyond this benchmark:
- Expanding from `1,203` RNAs / `2,560` Diseases to multi-biotype **RNADisease v4.0** (`6` ncRNA biotypes) with Disease Ontology (`doid.obo`) and **BioBERT** `768d` embeddings.
- Incorporating composite literature evidence weights $w_{ij}$ (PubMed PMID counts + confidence scores).
- Adding degree-matched negative sampling, temporal split validation ($T = 2020$), and threshold calibration for cold-start F1.
