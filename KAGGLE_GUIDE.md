# Running SSCLMD & ASMSG on Kaggle (Beginner-Friendly Guide)

Both **SSCLMD** (`ssclmd/`) and **ASMSG** (`asmsg/`) are set up to run on Kaggle GPUs (T4 / P100), including **side-by-side 5-fold cross-validation on ASMSG's main dataset** (`1,203` RNAs × `2,560` Diseases × `1,354` Drugs, `25,250` unique RNA–Disease pairs).

---

## Step 1: Zip Your Project Folders
On your PC inside `F:\code\SSCLMD-main`, select **these 3 items** together and compress them into a single ZIP (e.g. `ssclmd_asmsg.zip`):
- `ssclmd/`
- `asmsg/`
- `compare_results.py`

*(Optional: you can skip `ssclmd/checkpoints` before zipping if you want a smaller upload.)*

---

## Step 2: Upload to Kaggle as a Dataset
1. Go to [kaggle.com](https://www.kaggle.com) -> **Datasets** -> **+ New Dataset**.
2. Upload `ssclmd_asmsg.zip`.
3. Name it (e.g. `ssclmd-asmsg`) and click **Create**.

---

## Step 3: Create a Kaggle Notebook with GPU Enabled
1. Click **Code** -> **+ New Notebook**.
2. In the right panel under **Session options**:
   - **Accelerator**: select **GPU T4 x2** (or **GPU P100**).
   - **Internet**: turn **ON** (needed once to install `torch-geometric`).
3. Under **Input** -> **+ Add Input** -> attach your `ssclmd-asmsg` dataset.

---

## Step 4: Copy & Run These Cells in Kaggle

### Cell 1 — Install `torch-geometric` & copy files to `/kaggle/working`
```python
!pip install -q torch-geometric

import os, shutil, glob

# Automatically find where ssclmd/main.py is inside /kaggle/input
matches = glob.glob("/kaggle/input/**/ssclmd/main.py", recursive=True)
if not matches:
    matches = glob.glob("/kaggle/input/**/main.py", recursive=True)
if not matches:
    print("Available folders in /kaggle/input:", os.listdir("/kaggle/input"))
    raise FileNotFoundError("Could not find main.py in /kaggle/input.")

SRC_ROOT = os.path.dirname(os.path.dirname(matches[0]))
if not os.path.exists(os.path.join(SRC_ROOT, "code")):
    SRC_ROOT = os.path.dirname(matches[0])

print("Found project at:", SRC_ROOT)

WORK = "/kaggle/working/project"
if not os.path.exists(WORK):
    shutil.copytree(SRC_ROOT, WORK)

%cd /kaggle/working/project
!nvidia-smi
```

---

### Cell 2 — Run BOTH `ASMSG` & `SSCLMD` on ASMSG's Main Dataset (Same 5-Fold Splits!)

#### Option A: Run Both at the Same Time on `GPU T4 x2` (Fastest)
```python
%%bash
cd /kaggle/working/project

# GPU 0: ASMSG (uses RNA-FM 640d + ChemBERTa-2 384d + Drug edges + Adaptive Denoiser & Fusion)
cd /kaggle/working/project/asmsg
CUDA_VISIBLE_DEVICES=0 python train_asmsg_cv.py \
  --graph_path features/asmsg_hetero_graph.pt \
  --edgelist_dir ../ssclmd/dataset_asmsg \
  --epochs 80 \
  --checkpoint_dir /kaggle/working/checkpoints/asmsg > /kaggle/working/asmsg.log 2>&1 &

# GPU 1: SSCLMD on the exact same 5-fold RNA-Disease splits
cd /kaggle/working/project/ssclmd
CUDA_VISIBLE_DEVICES=1 python main.py \
  --dataset dataset_asmsg \
  --task_type MDA \
  --loss_ratio1 0.1 \
  --dimensions 1024 \
  --batch 1024 \
  --workers 2 \
  --epochs 80 \
  --checkpoint_dir /kaggle/working/checkpoints/ssclmd > /kaggle/working/ssclmd_asmsg.log 2>&1 &

wait
```

Check progress anytime from another cell:
```python
!tail -n 15 /kaggle/working/asmsg.log
!echo "---"
!tail -n 15 /kaggle/working/ssclmd_asmsg.log
```

#### Option B: Run Them One After Another (Single GPU)
```python
# 1. Run ASMSG (takes ~1-2 minutes on T4)
!cd /kaggle/working/project/asmsg && python train_asmsg_cv.py --epochs 80 --checkpoint_dir /kaggle/working/checkpoints/asmsg

# 2. Run SSCLMD on ASMSG's dataset (takes ~5-10 minutes on T4 with --batch 1024)
!cd /kaggle/working/project/ssclmd && python main.py --dataset dataset_asmsg --task_type MDA --loss_ratio1 0.1 --dimensions 1024 --batch 1024 --workers 2 --epochs 80 --checkpoint_dir /kaggle/working/checkpoints/ssclmd
```

---

### Cell 3 — View Side-by-Side Comparison Results
```python
!cd /kaggle/working/project && python compare_results.py \
  --asmsg_res /kaggle/working/checkpoints/asmsg/asmsg_MDA_results.txt \
  --ssclmd_res /kaggle/working/checkpoints/ssclmd/dataset_asmsg_MDA_results.txt
```

---

### Cell 4 — Cold-Start (Inductive) Benchmark (No Re-Upload Needed!)
Tests **U-S** (Unseen RNA), **S-U** (Unseen Disease), and **U-U** (Dual Cold-Start) using the files already in `/kaggle/working/project`:
```python
%%writefile /kaggle/working/project/cold_start_benchmark.py
# (Copy contents of cold_start_benchmark.py or run directly if already in project/)
```
See [cold_start_benchmark.py](file:///f:/ssclmd/SSCLMD-main/cold_start_benchmark.py) for the full script. Once saved in `/kaggle/working/project/`, run:
```python
!cd /kaggle/working/project && python cold_start_benchmark.py --epochs 80
```

---

## Other Commands (SSCLMD on `dataset1` / `dataset2`)
- **LDA (`dataset1`)**:
  ```python
  !cd /kaggle/working/project/ssclmd && python main.py --dataset dataset1 --task_type LDA --loss_ratio1 1.0 --dimensions 512 --batch 256 --workers 2 --epochs 80 --checkpoint_dir /kaggle/working/checkpoints
  ```
- **MDA (`dataset2`)**:
  ```python
  !cd /kaggle/working/project/ssclmd && python main.py --dataset dataset2 --task_type MDA --loss_ratio1 0.1 --dimensions 1024 --batch 256 --workers 2 --epochs 80 --checkpoint_dir /kaggle/working/checkpoints
  ```
- **LMI (`dataset2`)**:
  ```python
  !cd /kaggle/working/project/ssclmd && python main.py --dataset dataset2 --task_type LMI --loss_ratio1 0.1 --dimensions 1024 --batch 256 --workers 2 --epochs 80 --checkpoint_dir /kaggle/working/checkpoints
  ```

---

## Tips for Kaggle
- **Session timeout / resuming**: Both `main.py` and `train_asmsg_cv.py` save checkpoints every 10 epochs. Re-running the same command resumes automatically.
- **Large graphs**: `SSCLMD` automatically converts adjacency graphs to sparse CSR format so `dataset_asmsg` (`3,763` nodes, ~4.1M edges) fits easily in GPU VRAM.
