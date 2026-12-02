# FM-vs-Similarity Feature Ablation — Design (ARM 2, NEW files only)

Question: how much of ASMSG v2's performance comes from the foundation-model
node features (RNA-FM 640-d RNA, ChemBERTa 384-d drug, seeded-randn 128-d
disease) versus classical, leakage-controlled similarity-profile features?
This arm swaps the feature source and nothing else.

## Design (one factor changed)

| Node type | Baseline (adapter graph) | Similarity arm |
|---|---|---|
| RNA (1,094) | RNA-FM, 640-d | GIP profile `F_rna = A @ K_disease`, 2,483-d (= n_diseases) |
| Disease (2,483) | seeded `randn(seed=42)`, 128-d | GIP profile `F_disease = Aᵀ @ K_rna`, 1,094-d (= n_rnas) |
| Drug (1,354) | ChemBERTa, 384-d | **UNCHANGED ChemBERTa, 384-d** |

- `A` = binary RNA–disease association matrix of **one split's TRAINING
  positives only**, in graph indices, read from that split's persisted
  `rna_disease_train.json` (written by `evaluate.save_splits`; grid runs of
  `train_v2_ablation.py` persist under their own `output_dir/splits/seed<N>/`).
- GIP kernels (van Laarhoven et al. bandwidth normalisation):
  `γ_r = 1/mean_i‖A_i‖²`, `K_rna[i,j] = exp(−γ_r‖A_i−A_j‖²)`; likewise `γ_d`,
  `K_disease` on columns of `A`. Raw kernels are saved alongside, so a
  kernel-row feature variant needs no recomputation.
- **Drug side / RNA–drug edges: unchanged, deliberately.** The pipeline's
  supervision is RNA–disease only; RNA–drug edges enter message passing only
  (and the concurrent grid arm already ablates that bridge: on/off/randomised).
  Changing drug features too would confound two factors. The feature module
  never reads `rna_drug_*.json`.
- **Disease side:** replacing the seeded randn with GIP **is** the disease-side
  ablation (there is no real disease feature in the baseline to "keep").
- Everything else identical by construction: the graph builder variant loads
  the adapter graph and replaces only `rna.x` / `disease.x`, asserting
  `drug.x` and all four `edge_index` tensors are unchanged before saving.
  Splits, negatives, model, training loop, and message-passing edge
  restriction (train only) are untouched — training consumes the similarity
  graph through the existing `--graph` / config `graph` key.

## Leakage control

- Features are computed **per (seed, regime)** and saved per (seed, regime)
  under `outputs/features_similarity/<regime>_seed<seed>/`. There is no
  global feature file; a global GIP (computed from all positives) would be
  leakage and is a FAIL condition of this arm.
- The module validates its `--seed/--regime` against the split dir's
  `split_meta.json` (mismatch = hard error) and records the train file's
  SHA-256 in `feature_meta.json`.
- It opens only `rna_disease_train.json` + `split_meta.json`. The dry run
  proves this empirically (perturb test / perturb val → bit-identical
  features; remove one train pair → features change). See
  `outputs/features_similarity/random_seed42/DRY_RUN_EVIDENCE.json`.
- Honest caveat: GIP is transductive by nature. In `cold_rna`/`cold_disease`,
  held-out nodes have **all-zero feature rows** (their profiles are unknowable
  from train) — `feature_meta.json` reports zero-row counts per split. In the
  cold regimes this arm therefore tests "no usable node features for held-out
  nodes", which must be stated when reporting those cells; the `random`
  regime is the clean head-to-head.

## Optional RNA sequence similarity (built, separate variant)

Mature sequences ARE available cheaply: dataset-v2
`mapping_precursor_mature.csv` carries `mature_sequence` for all 3,259
mapping rows (fallback: `repo/datasets/miRBase/mature.fa`), and all 1,094
graph RNAs are miRNAs — verified in the dry run: 1,093/1,094 match a mature
sequence by name in the mapping and the mature.fa fallback recovers the
last one, for **1,094/1,094 coverage, zero missing** (`feature_meta.json`
records coverage and would name any missing RNA, which would get an
all-zero seq-sim row).
`gip_features.py --with-seq-sim` computes a 3-mer-composition cosine
similarity `S` (1,094×1,094, seconds of CPU) and saves a **separate**
concatenated file `rna_features_gip_seqsim.npy = [F_rna | S]`
(1,094 × 3,577); builder `--variant gip_seqsim` uses it. It is kept as a
distinct labelled variant so the headline ablation stays one-factor
(GIP only); seq-sim is the natural second classical arm because RNA-FM
itself is sequence-derived.

## Per-(seed, regime) generation commands

```bash
cd asmsg-work/v2   # python = ../venv/bin/python
# 1) features for one split (split-dir = THAT split's persisted folder;
#    grid example shown second)
../venv/bin/python src/features_similarity/gip_features.py \
    --seed 42 --regime random --split-dir outputs/splits/seed42 --with-seq-sim
../venv/bin/python src/features_similarity/gip_features.py \
    --seed 43 --regime random \
    --split-dir outputs/grid/random_on_seed43/splits/seed43 --with-seq-sim
# 2) graph for that split
../venv/bin/python src/graph/build_graph_similarity_v2.py \
    --seed 42 --regime random            # or --variant gip_seqsim
# 3) dry run / leakage evidence (seed 42 random only)
../venv/bin/python src/features_similarity/dry_run_similarity.py
```

## Integration notes (incl. blockers)

1. **BLOCKER — model input dims are hardcoded.** `src/models/asmsg_model_v2.py`,
   `ASMSGv2.__init__`: `lin_dict = {rna: Linear(640,…), drug: Linear(384,…),
   disease: Linear(128,…)}`. The constructor takes no input-dim arguments, and
   both `train.py` and `train_v2_ablation.py` instantiate it with only
   hidden/dropout/ssl/gated_fusion. Feeding the similarity graph (RNA 2,483-d,
   disease 1,094-d) will raise a matmul size error at the first forward pass.
   This arm does NOT edit the model. Minimal future fix (grid/model arm):
   add an `in_dims` parameter defaulting to `{"rna":640,"drug":384,"disease":128}`
   and construct `lin_dict` from it, wiring config keys through the trainer —
   or a model-variant file mirroring `train_v2_ablation.py`'s pattern.
2. **Config `disease_dim` must be 1094** for similarity runs: both trainers
   raise unless `cfg["disease_dim"] == data["disease"].x.shape[1]`. Set
   `disease_dim: 1094` and `graph: outputs/features_similarity/<regime>_seed<seed>/asmsg_hetero_graph_similarity.pt`
   in the run config (the ablation trainer honours the `graph` key;
   `train.py` takes `--graph`).
3. **Split provenance caveat:** features must be generated from the SAME
   persisted splits the training run will use. `train*.py` re-splits
   deterministically from (regime, seed, val/test frac) at run time and
   re-persists to its `output_dir/splits/seed<N>/`; generating features from
   that folder after a first run (or from any folder produced by the same
   config) is exact. Do not generate from a different run's folder.
4. No changes needed to `evaluate.py`, negatives, or the drug-bridge arm:
   the two ablations compose (similarity graph × `drug_bridge` on/off/
   randomised) because they touch disjoint parts of the graph.

## Dry-run evidence (seed 42, random)

See `outputs/features_similarity/random_seed42/DRY_RUN_EVIDENCE.json`
(shapes, finiteness, graph identity checks, leakage self-check results)
and `feature_meta.json` / `build_stats_similarity.json` in the same folder.
