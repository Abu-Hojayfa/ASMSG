# ASMSG: Adaptive Self-Supervised Multimodal Graph Learning for ncRNA–Disease Association Prediction

**ASMSG** is our primary research project for predicting non-coding RNA (ncRNA)–disease associations using multimodal foundation embeddings, heterogeneous graph learning, and adaptive contrastive denoising.  
This repository also includes **SSCLMD** (`ssclmd/`) as our closest baseline model, allowing direct side-by-side evaluation on the **exact same dataset and splits**.

---

## 1. Key Contributions

1. **Multimodal Heterogeneous Graph (`asmsg/features/asmsg_hetero_graph.pt`)**:
   - **1,203 RNA nodes** represented by **RNA-FM** sequence embeddings (`640d`)
   - **2,560 Disease nodes** (`128d` embeddings)
   - **1,354 Drug nodes** represented by **ChemBERTa-2** molecular embeddings (`384d`)
   - **25,250 unique RNA–Disease associations** plus auxiliary **RNA–Drug** target interactions
2. **Adaptive Dual-View Contrastive Learning (`asmsg/asmsg_model.py`)**:
   - `AdaptiveEdgeDenoiser`: A learned MLP gate that filters noisy edges when constructing contrastive graph views.
   - `AdaptiveMultimodalFusion`: Multi-head cross-modal attention + gating to fuse RNA and Disease embeddings.
   - Joint training objective combining **BCE Link Prediction**, **InfoNCE Contrastive Loss**, and **Margin Triplet Loss**.
3. **Fair Baseline Comparison (`ssclmd/` + `cold_start_benchmark.py`)**:
   - Benchmarks **ASMSG** directly against **SSCLMD** under identical **5-fold cross-validation** and **leakage-free cold-start** splits (**U-S**, **S-U**, **U-U**).

---

## 2. Project Structure

```text
ASMSG_Project/
├── .agents/
│   └── AGENTS.md                     # Agent context, project rules & verified state
├── asmsg/                            # Main ASMSG model & dataset
│   ├── asmsg_model.py                # ASMSG GNN + Edge Denoiser + Multimodal Fusion
│   ├── train_asmsg_cv.py             # 5-fold CV trainer for ASMSG
│   ├── features/
│   │   ├── asmsg_hetero_graph.pt     # Precomputed heterogeneous graph
│   │   ├── rna_names_order.csv       # RNA node index mapping
│   │   └── drug_names_order.csv      # Drug node index mapping
│   └── checkpoints/                  # Saved ASMSG results
├── ssclmd/                           # SSCLMD baseline model
│   ├── main.py                       # SSCLMD 5-fold CV entry point
│   ├── train.py                      # SSCLMD training loop (sparse CSR optimized)
│   ├── layer.py                      # SSCLMD dual-view GCN + contrastive loss
│   ├── data_preprocess.py            # Graph & fold loader
│   ├── prepare_asmsg_dataset.py      # Exports ASMSG dataset into SSCLMD format
│   ├── dataset_asmsg/                # Shared benchmark dataset (25,250 positive pairs)
│   └── checkpoints/                  # Saved baseline results
├── compare_results.py                # Side-by-side 5-fold CV table generator
├── cold_start_benchmark.py           # U-S, S-U, and U-U inductive cold-start evaluator
├── KAGGLE_GUIDE.md                   # Beginner-friendly Kaggle GPU instructions
├── ASMSG_Action_Plan.md              # Project roadmap & verification checklist
├── ASMSG_Complete_Methodology.md     # Full technical methodology & empirical report
└── README.md
```

---

## 3. Verified Benchmark Results (`dataset_asmsg` MDA, 80 Epochs)

### A. Standard 5-Fold Cross-Validation (Transductive)
| Model | Mean AUROC | Mean AUPRC | Mean F1 |
| :--- | :---: | :---: | :---: |
| **SSCLMD** | **0.9761 ± 0.0016** | **0.9753 ± 0.0021** | **0.9211 ± 0.0028** |
| **ASMSG** | 0.9606 ± 0.0051 | 0.9603 ± 0.0038 | 0.8986 ± 0.0039 |

### B. Inductive Cold-Start Benchmark (Zero Training Edges on Test Nodes)
| Scenario | Model | AUROC | AUPRC | F1 |
| :--- | :--- | :---: | :---: | :---: |
| **U-S** *(Unseen RNA, Seen Disease)* | **SSCLMD** | **0.8605** | 0.8499 | **0.2583** |
| | **ASMSG** | 0.8544 | **0.8526** | 0.0000 |
| **S-U** *(Seen RNA, Unseen Disease)* | **SSCLMD** | **0.9155** | **0.8870** | 0.1244 |
| | **ASMSG** | 0.8502 | 0.8204 | **0.1466** |
| **U-U** *(Dual Cold-Start: Unseen RNA & Disease)* | **SSCLMD** | 0.3950 | 0.3860 | 0.0000 |
| | **ASMSG** | **0.6963** | **0.6646** | 0.0000 |

> **Why this matters:** In standard random 5-fold CV, SSCLMD benefits from GIPK similarity built on known edges. However, in the **Dual Cold-Start (`U-U`)** regime—where newly discovered RNAs and diseases have zero known associations—SSCLMD's GIPK collapses (`0.3950` AUROC), whereas **ASMSG achieves `0.6963` AUROC (+30.13% improvement)** thanks to pretrained biological sequence and multimodal embeddings.

---

## 4. How to Run

### Run on Kaggle GPUs (Recommended)
Follow the step-by-step instructions and copy-paste cells in [KAGGLE_GUIDE.md](KAGGLE_GUIDE.md).

### Run Locally
```bash
# 1. Run ASMSG (5-Fold CV)
cd asmsg
python train_asmsg_cv.py --epochs 80 --checkpoint_dir checkpoints

# 2. Run SSCLMD on the exact same ASMSG dataset (5-Fold CV)
cd ../ssclmd
python main.py --dataset dataset_asmsg --task_type MDA --loss_ratio1 0.1 --dimensions 1024 --batch 1024 --epochs 80 --checkpoint_dir checkpoints

# 3. Print Side-by-Side 5-Fold Comparison
cd ..
python compare_results.py --asmsg_res asmsg/checkpoints/asmsg_MDA_results.txt --ssclmd_res ssclmd/checkpoints/dataset_asmsg_MDA_results.txt

# 4. Run Inductive Cold-Start Benchmark (U-S, S-U, U-U)
# Desktop / Local (use --workers 0 on Windows)
python cold_start_benchmark.py --epochs 80 --workers 0 --checkpoint_dir asmsg/checkpoints/cold_start

# Kaggle (uses default /kaggle/working/checkpoints/cold_start)
# python cold_start_benchmark.py --epochs 80
```
