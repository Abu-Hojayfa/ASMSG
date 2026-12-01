# ASMSG v2 — Addendum (new files, nothing existing changed)

## What was built
- `src/graph/build_hetero_graph_v2.py` — de-duplicating builder. Prints raw and
  UNIQUE edge counts; exact-then-alias RNA matching (no fuzzy prefix match);
  unmatched names logged to `outputs/unmatched_names.csv`; diseases sorted and
  saved to `outputs/features/disease_names_order.csv`; reverse edges actually
  created; RNA–drug edge renamed `targets` → `interacts_with` (DR_Curated is
  response/interaction data, not validated targeting); `pathlib` paths, fixed seed.
  Disease features: `datasets/baseline/sd.csv` is a headerless, label-less matrix,
  so its rows cannot be aligned to named diseases — the builder detects this,
  logs it in `outputs/build_stats.json`, and uses seeded `torch.randn` features
  (seed recorded) instead of v1's unseeded randn.
- `src/models/asmsg_model_v2.py` — HeteroSAGE, v1 dims (RNA 640→128, drug 384→128,
  disease 128→128, 2 layers, dropout 0.3 link head), reverse convs fed.
  Optional flags, off by default: `ssl` (edge-dropout views + InfoNCE on RNA
  embeddings) and `gated_fusion` (learnable per-edge-type gates, softmax-
  normalised over the edge types feeding each destination node type, instead
  of mean. Honest no-op case: destinations fed by a single edge type —
  `disease` and `drug` here — get softmax weight exactly 1.0; only `rna`,
  fed by two reverse edge types, is genuinely gated).
- `src/train.py`, `src/evaluate.py`, `configs/default.yaml`, `requirements.txt` —
  split AFTER dedup, pair-disjoint, val/test edges removed from message passing,
  splits persisted per seed to `outputs/splits/seed<N>/` (every seed, not just
  the first); regimes `random` / `cold_rna` / `cold_disease`; in `cold_rna`
  the held-out RNAs are also forced out of the RNA–drug train split, and
  training negatives are masked so held-out nodes never appear in them;
  negative sampling uniform or degree-biased (targets ∝ (train-only
  degree)^0.75 — not degree-matched), ratio configurable, with independent
  per-split RNG streams and an asserted pairwise-disjointness check across
  train/val/test negative sets; the sampler reports loudly when it
  under-delivers; metrics AUC, AUPR (global) and Hits@10, Hits@50, Recall@50,
  MRR computed PER QUERY (each RNA ranked against its own candidate
  negatives, averaged over queries); AdamW, early stopping on val AUPR, seed
  loop reporting mean ± sample std (ddof=1), best checkpoint to `outputs/`.
  The builder's unmatched-name failure (`--max-unmatched-frac`, default 0.5)
  fires BEFORE any graph is saved, and `sd.csv` is never used as disease
  features (headerless/label-less rows cannot be aligned; a shape
  coincidence is not alignment) — seeded randn is used and logged instead.

## Honest regime labelling
- `random` is **transductive**: test RNAs/diseases also appear in training edges.
  Do not describe results from it as cold-start or inductive.
- `cold_rna` / `cold_disease` hold out all pairs of unseen RNAs / diseases.
  Note disease features are seeded random vectors, so cold-disease results
  measure structure only, not disease semantics.

## Run locally
```bash
python -m venv venv && source venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/graph/build_hetero_graph_v2.py --data-dir . --out-dir outputs
python src/train.py --config configs/default.yaml
# smoke test (synthetic miniature data, NOT a result):
python src/train.py --synthetic --epochs 5 --seeds 42
```

## Run on Kaggle
Create a notebook, add this repo as a dataset / clone it, then in cells:
```bash
!pip install -q torch-geometric==2.8.1
!python src/graph/build_hetero_graph_v2.py --data-dir /kaggle/working/ASMSG --out-dir /kaggle/working/outputs
!python src/train.py --config configs/default.yaml
```
Use a GPU session if available; the code is device-agnostic CPU code as written
(no `.cuda()` calls), so GPU use requires moving data/model to the device —
that change has NOT been made or tested here.

## Status of testing (2026-12-01)
Sandbox smoke test on synthetic data only (builder dedup, splits, training loop,
SSL and gated-fusion flags) — see the build report for exact numbers.
A real-data run had NOT been completed at the time of writing; no metric in
this addendum is a real-data result, and the v1 README's preliminary metrics
are not reproduced or endorsed here.
