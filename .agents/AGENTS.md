# ASMSG Agent Memory & Context

This file stores critical project state, paths, verified benchmark results, and execution rules for **ASMSG** and its baseline comparison against **SSCLMD**. Keep it synchronized whenever experiments or files change.

---

## 1. Project Constraints & Execution Rules
- **Virtual Environment (Local Windows)**: Use `f:\code\SSCLMD-main\.venv\Scripts\python.exe` for running local scripts.
- **Workspace Scope**: Keep all clean project code, datasets, scripts, and outputs inside `f:\code\SSCLMD-main\ASMSG_Project\`.
- **Kaggle GPU Execution**: Use [KAGGLE_GUIDE.md](../KAGGLE_GUIDE.md) for T4 / P100 GPU runs.
- **Coding Style**: Keep all code easy to read and beginner-friendly.
- **Agent Maintenance Rule**: Whenever benchmarks, scripts, or project phases are updated, immediately update `.agents/AGENTS.md`, `README.md`, `ASMSG_Action_Plan.md`, and `ASMSG_Complete_Methodology.md`.

---

## 2. Clean Folder Structure (`ASMSG_Project/`)
- `asmsg/` — **Main Project (ASMSG)**:
  - `asmsg_model.py`: Heterogeneous GraphSAGE + `AdaptiveEdgeDenoiser` + `AdaptiveMultimodalFusion` + InfoNCE & Margin Triplet losses.
  - `train_asmsg_cv.py`: 5-fold cross-validation trainer using identical splits to SSCLMD.
  - `features/asmsg_hetero_graph.pt`: PyG `HeteroData` (`1,203` RNAs @ `640d` RNA-FM, `2,560` Diseases @ `128d`, `1,354` Drugs @ `384d` ChemBERTa-2).
  - `checkpoints/`: Saved ASMSG evaluation logs (`asmsg_MDA_results.txt`, `cold_start_comparison.txt`).
- `ssclmd/` — **Baseline Model (SSCLMD)**:
  - `main.py`, `train.py`, `layer.py`, `data_preprocess.py`, `data_preparation.py`, `calculating_similarity.py`, `parms_setting.py`, `utils.py`.
  - `prepare_asmsg_dataset.py`: Converts `asmsg_hetero_graph.pt` into `ssclmd/dataset_asmsg/` (`25,250` positive pairs, `100,000` negatives, `22`-NN attribute graphs).
  - `checkpoints/`: Saved SSCLMD results (`dataset_asmsg_MDA_results.txt`, `cold_start_comparison.txt`, plus legacy `dataset1`/`dataset2` logs).
- Root utilities:
  - `compare_results.py`: Side-by-side 5-fold CV comparison formatter.
  - `cold_start_benchmark.py`: Leakage-controlled **U-S**, **S-U**, and **U-U** inductive cold-start evaluator.
  - `KAGGLE_GUIDE.md`: Copy-paste Kaggle notebook guide.

---

## 3. Verified Benchmark Results (`dataset_asmsg` MDA, 80 Epochs)

### A. Transductive 5-Fold Cross-Validation (Identical Random Splits)
| Model | Mean AUROC | Mean AUPRC | Mean F1 |
| :--- | :---: | :---: | :---: |
| **SSCLMD** | **0.9761 +/- 0.0016** | **0.9753 +/- 0.0021** | **0.9211 +/- 0.0028** |
| **ASMSG** | 0.9606 +/- 0.0051 | 0.9603 +/- 0.0038 | 0.8986 +/- 0.0039 |

### B. Inductive Cold-Start Benchmark (Seed = 42, Zero Training Edges on Test Nodes)
| Scenario | Model | AUROC | AUPRC | F1 |
| :--- | :--- | :---: | :---: | :---: |
| **U-S** (Unseen RNA) | SSCLMD | **0.8605** | 0.8499 | **0.2583** |
| | ASMSG | 0.8544 | **0.8526** | 0.0000 |
| **S-U** (Unseen Disease) | SSCLMD | **0.9155** | **0.8870** | 0.1244 |
| | ASMSG | 0.8502 | 0.8204 | **0.1466** |
| **U-U** (Dual Cold-Start) | SSCLMD | 0.3950 | 0.3860 | 0.0000 |
| | ASMSG | **0.6963** | **0.6646** | 0.0000 |

### Key Scientific Takeaway
- In **transductive 5-fold CV**, SSCLMD achieves higher scores because its Gaussian Interaction Profile Kernel (GIPK) directly encodes known neighborhood topology.
- In **dual cold-start (`U-U`)** where neither RNA nor disease has prior edges, SSCLMD collapses below random guessing (`0.3950` AUROC) because GIPK becomes all zeros, whereas **ASMSG maintains `0.6963` AUROC (+0.3013 gain)** via RNA-FM and multimodal foundation embeddings.

---

## 4. Next Planned Improvements (v2 Roadmap)
1. **Optimize F1 Classification Thresholding in Cold-Start**: Tune decision threshold (instead of fixed `0.5`) or balance positive/negative loss weights to improve ASMSG's F1 score in `U-S` and `U-U`.
2. **Scale to Full Multi-Biotype v2 Curation**: Integrate the `ASMSG-feature-asmsg-v2` data curation pipeline (RNADisease v4.0, BioBERT 768d disease embeddings, continuous PMID weights, and identity/ontology-clustered splits).
3. **Additional Baselines & Plots**: Generate ROC/PR curves and add multi-seed statistical tests (`seed = 42..46`).
