# ASMSG: Master Action & Implementation Plan
**Adaptive Self-Supervised Multimodal Graph Learning for ncRNA–Disease Association Prediction**

---

## 1. Current Project Progress Tracker

| Phase / Module | Status | Summary of Implementation & Verified Output |
| :--- | :---: | :--- |
| **Phase 1: Heterogeneous Multimodal Graph** | **COMPLETED** | Built `asmsg/features/asmsg_hetero_graph.pt` (`1,203` RNAs @ `640d` RNA-FM, `2,560` Diseases @ `128d`, `1,354` Drugs @ `384d` ChemBERTa-2, `25,250` unique RNA–Disease edges + Drug–RNA interactions). |
| **Phase 2: ASMSG Model & Dual-View Learning** | **COMPLETED** | Implemented `asmsg/asmsg_model.py` featuring Heterogeneous GraphSAGE, `AdaptiveEdgeDenoiser`, `AdaptiveMultimodalFusion`, InfoNCE loss, and Margin Triplet loss. |
| **Phase 3: Fair Baseline Alignment (SSCLMD)** | **COMPLETED** | Exported `ssclmd/dataset_asmsg/` via `prepare_asmsg_dataset.py` and upgraded `ssclmd/train.py` with sparse CSR adjacency (`to_torch_csr_tensor`) for memory-efficient GPU training. |
| **Phase 4: Transductive 5-Fold CV Benchmark** | **COMPLETED** | Evaluated both models on identical 5-fold CV splits (`dataset_asmsg` MDA, 80 epochs): SSCLMD (`0.9761` AUROC) vs ASMSG (`0.9606` AUROC). |
| **Phase 5: Inductive Cold-Start Benchmark** | **COMPLETED** | Built `cold_start_benchmark.py` and evaluated leakage-free **U-S**, **S-U**, and **U-U** splits. Demonstrated ASMSG's **+0.3013 AUROC** advantage in Dual Cold-Start (`0.6963` vs `0.3950`). |
| **Phase 6: v2 Scale-Up & Publication Polish** | **NEXT / PLANNED** | Decision threshold calibration (for cold-start F1), 5-seed statistical significance testing, ROC/PR curve generation, and scaling to full multi-biotype RNADisease v4.0 + BioBERT v2 dataset. |

---

## 2. Technical Architecture & Objective

```text
   [ RNA-FM 640d ]          [ Disease 128d ]         [ ChemBERTa-2 384d ]
         │                         │                          │
         └─────────────────────────┼──────────────────────────┘
                                   ▼
                 PyG Heterogeneous Graph (HeteroData)
             (RNA–Disease associations + RNA–Drug targets)
                                   │
                    ┌──────────────┴──────────────┐
                    ▼                             ▼
           View 1: Original Graph        View 2: Adaptive Edge-Denoised View
            (Hetero GraphSAGE)            (Learned MLP Edge Masking + Dropout)
                    └──────────────┬──────────────┘
                                   ▼
         Joint Loss = BCE + λ1 * InfoNCE + λ2 * Margin Triplet
                                   │
                                   ▼
       Adaptive Multimodal Fusion (Multi-Head Attention + Sigmoid Gate)
                                   │
                                   ▼
                 Link Prediction Probability  ŷ ∈ [0, 1]
```

### A. Adaptive Edge-Denoising Gating MLP
Instead of uniform random edge dropout, ASMSG scores each edge $(i, j)$ using endpoint representations:
$$p_{ij} = \sigma \left( \mathbf{W}_2 \, \text{ReLU}(\mathbf{W}_1 [\mathbf{h}_i \,||\, \mathbf{h}_j] + \mathbf{b}_1) + b_2 \right)$$
Edges below threshold $\tau = 0.5$ are pruned in the secondary contrastive view so message passing focuses on structurally consistent links.

### B. Joint Multi-Task Loss Objective
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}} + \lambda_1 \mathcal{L}_{\text{InfoNCE}} + \lambda_2 \mathcal{L}_{\text{Triplet}}$$
with default weights $\lambda_1 = 0.1$ and $\lambda_2 = 0.05$.

---

## 3. Next Action Items (Phase 6 — Strengthening for Publication)

1. **Cold-Start F1 Calibration (`cold_start_benchmark.py`)**:
   - Currently, ASMSG outputs well-ranked probabilities in cold-start (`0.8544` U-S, `0.6963` U-U AUROC) but gets low F1 at a fixed `0.5` cutoff because unseen nodes lack message-passing degree boost.
   - **Action**: Evaluate Youden's $J$ / validation-tuned threshold or Focal/weighted BCE loss so F1 accurately reflects ranking quality.
2. **Multi-Seed Statistical Rigor**:
   - Run `cold_start_benchmark.py` across 5 seeds (`42, 43, 44, 45, 46`) and report `Mean ± Std` plus paired significance tests against SSCLMD.
3. **Publication Visualizations**:
   - Save ROC curves, Precision-Recall curves, and a side-by-side Transductive (`S-S`) vs Cold-Start (`U-S`, `S-U`, `U-U`) bar chart.
4. **Full v2 Dataset Integration (Optional Scale-Up)**:
   - Integrate the full multi-biotype RNADisease v4.0 curation pipeline (lncRNA, circRNA, piRNA, miRNA, snoRNA) with BioBERT `768d` disease embeddings, continuous PubMed evidence weights $w_{ij}$, and degree-matched negative sampling.

---

## 4. Rigorous Verification Checklist

1. **Zero Data Leakage in Cold-Start**:
   - `cold_start_benchmark.py` recomputes SSCLMD's GIPK matrix **only** from `train_data`, and removes `("rna", "targets", "drug")` edges for held-out test RNAs in `ASMSG`.
2. **Identical Splits for Fair Comparison**:
   - `train_asmsg_cv.py` uses the exact same `np.random.seed(0)` shuffle and `KFold(n_splits=5)` split logic as `ssclmd/data_preprocess.py`.
3. **Reproducible Checkpoints**:
   - All verified metrics are saved in `asmsg/checkpoints/` and `ssclmd/checkpoints/`.
