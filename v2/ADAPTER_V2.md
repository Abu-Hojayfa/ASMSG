# ADAPTER_V2 — dataset-v2 → v2 training pipeline

Location of this file: `asmsg-work/v2/ADAPTER_V2.md` (v2 root).
Adapter code: `asmsg-work/v2/src/graph/build_graph_from_dataset_v2.py` (NEW).
Nothing existing was modified: not `build_hetero_graph_v2.py`, not
`train.py`, not `evaluate.py`, not any dataset-v2 file. No old file deleted.

## What was built

`build_graph_from_dataset_v2.py` constructs the same `HeteroData` structure
the v2 builder produces and `train.py` consumes — node types
`rna`/`drug`/`disease`; edge types `(rna, associates_with, disease)` and
`(rna, interacts_with, drug)` plus the reverse edges
`(disease, rev_associates_with, rna)` / `(drug, rev_interacts_with, rna)` —
directly from the verified dataset-v2 CSVs and the existing feature
matrices in `repo/features/` (`rna_features_rnafm.npy` 1203×640,
`drug_features_chemberta.npy` 1354×384), gathered via each node's
`feature_index`. Edges are de-duplicated to unique pairs exactly like the
builder's `dedup()` (first occurrence wins).

Outputs (all NEW, under `v2/outputs/dataset_v2/`):
- `asmsg_hetero_graph_dataset_v2.pt` — the graph
- `build_stats.json` — counts + every exclusion with reason
- `edge_attributes_rna_disease.csv`, `edge_attributes_rna_drug.csv` — sidecars
- `rna_nodes_order.csv`, `drug_nodes_order.csv`, `disease_nodes_order.csv` —
  graph_index → dataset id / feature_index mapping

## Population decision (documented, nothing silently dropped)

**What the v2 builder does about featureless nodes — checked in its code:**
it has *no* RNA/drug feature fallback at all. Its node sets ARE the feature
tables (`features/rna_names_order.csv` / `drug_names_order.csv`): a node
exists iff it has a feature row, and it asserts the feature matrix shape
equals the node count. The builder's only seeded-`randn` fallback is for
*disease* features (its M4 fix: `sd.csv` is headerless/label-less and is
never used; `torch.randn((n_diseases, 128), generator=manual_seed(42))`).

**What the adapter mirrors:** exactly that.
- RNA nodes = the 1,094 dataset-v2 RNAs with `has_rnafm_feature=true`.
  The other **28,859** human RNAs (`feature_index=-1`) are excluded — no
  features exist for them and inventing `randn` features would NOT be
  mirroring the builder, it would be fabricating data.
- Drug nodes = the 1,354 drugs with `has_chemberta_feature=true`;
  **119** featureless drugs excluded, same reason.
- Disease nodes = **all 2,483** rows of `nodes_disease.csv`, indexed in
  **file order** (not re-sorted / re-derived — dataset-v2 is already
  normalised; this differs deliberately from the builder, which derives a
  sorted disease set from raw edge names). Disease features = seeded
  `randn` (seed 42, dim 128), generator-identical to the builder, honestly
  logged in `build_stats.json` — dataset-v2 ships no disease features.
- Feature-bearing nodes are kept even if every one of their edges was
  excluded (the builder likewise keeps all feature-table nodes).
  Graph nodes: **rna=1,094, drug=1,354, disease=2,483**.
- Trainable (edge-bearing) population inside the graph:
  **932 RNAs** with ≥1 RNA–disease edge (matches dataset-v2's verified
  "distinct RNAs with disease edge and feature" = 932), 1,085 RNAs with ≥1
  RNA–drug edge, 1,092 RNAs with any edge, 194 drugs with an edge,
  2,163 diseases with an edge.

### Every exclusion count (also in `build_stats.json`)

| Exclusion | Count | Reason |
|---|---|---|
| RNA nodes without RNA-FM feature | 28,859 | `feature_index=-1`; builder has no RNA fallback |
| Drug nodes without ChemBERTa feature | 119 | `feature_index=-1`; builder has no drug fallback |
| RNA–disease edge rows dropped (RNA featureless) | 32,226 of 79,903 | endpoint node excluded |
| RNA–drug edge rows dropped, RNA featureless only | 15,328 of 25,648 | endpoint node excluded |
| RNA–drug edge rows dropped, drug featureless only | 824 | endpoint node excluded |
| RNA–drug edge rows dropped, both featureless | 487 | endpoint nodes excluded |
| RNA–disease duplicate rows collapsed by dedup | 485 of 47,677 retained rows | builder `dedup()`; rows preserved in sidecar |
| RNA–drug duplicate rows collapsed by dedup | 1,777 of 9,009 retained rows | builder `dedup()`; rows preserved in sidecar |

Resulting graph edges (unique pairs, forward; reverse copies equal):
**RNA–disease 47,192** (= 79,384 dataset-wide unique pairs − 32,192 pairs
whose RNA is featureless; nothing else lost) and **RNA–drug 7,232**
(= 23,466 dataset-wide unique pairs restricted to feature-bearing
endpoints). Diseases with no retained edge: 320 of 2,483 stay as isolated
nodes (85 had no edges even dataset-wide).

## Edge attributes — sidecars

`HeteroData` from the builder carries `edge_index` only, so attributes live
in sidecar CSVs in the output dir, **keyed by `edge_position`** = the column
index in the forward `edge_index` tensor:
- `edge_attributes_rna_disease.csv`: `edge_position, src/dst_graph_index,
  rna_id, disease_id, n_source_rows, source_edge_ids, arm_ambiguous_any,
  arm_ambiguous_all, locus_ambiguous_any, mapping_types, sources, pmid_list`
  (unions over all source rows collapsed into that unique pair).
- `edge_attributes_rna_drug.csv`: same plus `phenotype_effects` (ALL
  distinct effects for the pair, `;`-joined) and
  `phenotype_effect_conflict` — conflicting resistant/sensitive pairs keep
  both values, never collapsed to one.

**arm_ambiguous:** both mature arms of a precursor-level association are
separate dataset-v2 edges to *different RNA nodes*; both are kept as
separate graph edges. Collapsing to a single (-5p) arm — the old builder
alias-table behaviour — is NOT done anywhere in the adapter.

## How train.py consumes it (no train.py edit needed)

train.py already has a `--graph` flag. Entry point is the new config +
that flag:

```
# build (defaults resolve inside asmsg-work; override paths on Colab)
<venv>/bin/python src/graph/build_graph_from_dataset_v2.py \
    --dataset-dir <path-to-dataset-v2> --features-dir <path-to-repo/features> \
    --out-dir outputs/dataset_v2

# full run (Colab)
python src/train.py --config configs/dataset_v2.yaml \
    --graph outputs/dataset_v2/asmsg_hetero_graph_dataset_v2.pt

# smoke (2 epochs, 1 seed, CPU)
python src/train.py --config configs/dataset_v2_smoke.yaml \
    --graph outputs/dataset_v2/asmsg_hetero_graph_dataset_v2.pt
```

## Tests

`v2/tests/test_adapter_v2.py` (plain script, style of `test_fixes.py`):
rebuilds into a temp dir and checks (a) node/edge counts vs the CSVs,
(b) unique RNA–disease pairs == 47,192 with the exact adjustment accounted,
(c) feature alignment for 10 random RNAs + 5 drugs against the `.npy`
matrices at `feature_index`, (d) reverse-edge symmetry, (e) no NaNs, plus
sidecar accounting. All pass (see completion marker / report).
