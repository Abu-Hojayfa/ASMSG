# Adapter Notes — dataset-v2 CSVs → v2 pipeline inputs

Documentation only. No pipeline code was changed to write this file.
Based on reading `v2/src/graph/build_hetero_graph_v2.py` (the builder),
`v2/src/train.py`, and the actual headers of the dataset-v2 CSVs in this folder.

## What the v2 builder actually expects (real-data mode)

The builder does **not** read node/edge CSVs. With `--data-dir <repo-root>` it reads:

| Builder input | Used as |
|---|---|
| `features/rna_names_order.csv` (column `RNA_Name`) | RNA node order = RNA indices |
| `features/drug_names_order.csv` (column `Drug_Name`) | Drug node order = drug indices |
| `features/rna_features_rnafm.npy` | RNA features; asserted shape `(len(rna_names), 640)` |
| `features/drug_features_chemberta.npy` | Drug features; asserted shape `(len(drug_names), 384)` |
| `datasets/hmdd/alldata_v4.xlsx` (columns `miRNA`, `disease`) | Raw RNA–disease pairs (names) |
| `datasets/lncrnadisease/website_alldata.tsv` (columns `ncRNA Symbol`, `Disease Name`) | Raw RNA–disease pairs (names) |
| `datasets/ncrnadrug/DR_Curated.xlsx` (columns `ncRNA_Name`, `Drug_Name`) | Raw RNA–drug pairs (names) |
| `datasets/baseline/sd.csv` | Detected but **never used** as disease features (headerless/label-less; seeded `randn` used instead) |

It emits one `HeteroData` graph (`asmsg_hetero_graph_v2.pt`) with node types
`rna` / `drug` / `disease` and edge types `(rna, associates_with, disease)` and
`(rna, interacts_with, drug)` plus their reverse edges. `src/train.py` consumes
only that `.pt` graph (or builds a synthetic one); it reads no CSVs either.

Diseases in the builder are **not** read from a file: they are
`sorted(set(lowercased disease names from the raw edge sources))`, in that
sorted order, and that order is written to `features/disease_names_order.csv`.

## How dataset-v2 maps onto those inputs

### Nodes

| dataset-v2 file | Builder counterpart | Mapping |
|---|---|---|
| `nodes_rna.csv` — `rna_id, rna_name, rna_type, species, mirbase_accession, precursor_names, has_rnafm_feature, feature_index` (29,953 rows) | `features/rna_names_order.csv` (`RNA_Name`) | `rna_name` ↔ `RNA_Name`, **but only for the feature-bearing subset** (see Feature alignment). `rna_id` (`RNA00000`, …) is a dataset-v2-local key; the builder's RNA index is the row position in `rna_names_order.csv` / the `.npy` feature matrix. The two index spaces are different — join on `feature_index`, never on row order or on `rna_id`. |
| `nodes_drug.csv` — `drug_id, drug_name, salt_base_group, in_salt_group, drugbank_id, has_chemberta_feature, feature_index` (1,473 rows) | `features/drug_names_order.csv` (`Drug_Name`) | `drug_name` ↔ `Drug_Name`. Same caveat: `drug_id` is dataset-local; use `feature_index` to reach the ChemBERTa matrix. 1,354 of 1,473 drugs have `has_chemberta_feature=true`. `salt_base_group` / `in_salt_group` have no builder counterpart (builder keeps drug names as-is). |
| `nodes_disease.csv` — `disease_id, normalised_key, raw_names, n_raw_forms, mesh_id, doid, ontology_status` (2,483 rows) | Builder's derived disease set | `normalised_key` (lowercase, punctuation/whitespace-canonicalised) is the closest match to the builder's disease-map key (lowercased raw name). **Not identical in general:** the builder lowercases only, while dataset-v2 also canonicalises punctuation/whitespace and preserves the originals in `raw_names`. `disease_id` is dataset-local; the builder's disease index is position in its sorted disease list. `mesh_id`/`doid` are empty (`ontology_status=not_mapped…`) and have no builder use. |

### Edges

| dataset-v2 file | Builder edge type | Mapping |
|---|---|---|
| `edges_rna_disease.csv` — `edge_id, rna_id, rna_name, disease_id, disease_key, source, source_rna_name, mapping_type, locus_ambiguous, arm_ambiguous, pmid_list, n_evidence_rows, evidence_codes` (79,903 edges; 79,384 unique RNA–disease pairs) | `(rna, associates_with, disease)` | Conceptually the same pairs the builder derives from HMDD + LncRNADisease, **but already resolved**: dataset-v2 edges carry mature RNA names (`rna_name`), the pre-mapping source name (`source_rna_name`), how it was mapped (`mapping_type`), and aggregated evidence (`pmid_list`, `n_evidence_rows`). The builder instead starts from the raw `.xlsx`/`.tsv` names and re-derives pairs itself. Feeding dataset-v2 edges into the builder as-is is not possible without an adapter that builds `edge_index` directly from `rna_id`/`disease_id` (or from names via `feature_index` / `normalised_key`). |
| `edges_rna_drug.csv` — `edge_id, rna_id, rna_name, drug_id, drug_name, phenotype_effect, phenotype_diseases, conditions, pmid_list, n_evidence_rows, source, source_rna_name, mapping_type, locus_ambiguous, arm_ambiguous` (25,648 edges; 23,466 unique pairs) | `(rna, interacts_with, drug)` | Same relationship to `DR_Curated.xlsx`. **Loss if routed through the builder:** the builder deduplicates to unique (RNA, drug) pairs and has no slot for `phenotype_effect` — the 1,683 (RNA, drug) pairs with conflicting resistant/sensitive phenotypes (see `review_rna_drug_conflicts.csv`) would collapse into single edges and the effect distinction would be lost. |

### Feature alignment — the hard constraint

- The RNA-FM feature table has 1,203 rows. In dataset-v2's primary (human)
  release, **1,094 RNAs have features**: `nodes_rna.csv` rows with
  `has_rnafm_feature=true` and `feature_index` = that RNA's row in
  `rna_features_rnafm.npy` (640-dim). The remaining 109 feature rows belong to
  the non-human RNAs moved to `nodes_rna_nonhuman_supplementary.csv`.
- The other 28,859 human RNA nodes have `has_rnafm_feature=false`,
  `feature_index=-1`. The builder asserts `rna_x.shape == (len(rna_names), 640)`,
  so `nodes_rna.csv` **cannot** be used wholesale as `rna_names_order.csv`:
  an adapter must either (a) restrict the graph to the 1,094 feature-bearing
  RNAs (the population the model can actually use — 932 distinct RNAs /
  47,192 unique RNA–disease pairs per `DATA_CARD.md`), ordered by
  `feature_index`, or (b) supply features for the rest, which do not exist in
  this package. Option (a) is the only mapping supported by the files as shipped.
- Drugs are analogous but less severe: 1,354 of 1,473 drug nodes carry a
  `feature_index` into the 384-dim ChemBERTa matrix; 119 do not.

### `arm_ambiguous` handling

- Dataset-v2 expands each precursor-level HMDD/ncRNADrug association to
  **both mature arms** as separate edges, flagged `arm_ambiguous=true`
  (55,133 of 79,903 disease edges; 2,910 of 25,648 drug edges).
  Single-product precursors and direct-symbol edges carry
  `arm_ambiguous=false`; family-stem expansions also carry
  `locus_ambiguous=true`. `mapping_precursor_mature.csv` is the mapping table
  behind this, and `guide_arm_comparison.csv` quantifies the unambiguous
  subset (24,770 edges / 16,831 RNAs). No guide arm is guessed anywhere.
- The builder has **no equivalent concept**: its RNA resolution is exact
  (case-insensitive) matching plus a hard-coded 6-entry alias table
  (`hsa-mir-21` → `hsa-miR-21-5p`, etc.) that silently picks the `-5p` arm.
  So the builder and dataset-v2 disagree by design on precursor names:
  the builder picks one arm via alias; dataset-v2 emits both arms and flags
  them. An adapter consuming dataset-v2 edges should preserve the
  `arm_ambiguous` / `locus_ambiguous` flags (e.g. as edge attributes or by
  filtering to the unambiguous subset); routing the raw source names back
  through the builder's alias path would silently undo the both-arms policy.

## What does not map cleanly (stated, not guessed)

1. **No direct ingestion path exists.** The builder reads raw source files
   (`.xlsx`/`.tsv`) + `.npy` features; dataset-v2 ships resolved node/edge
   CSVs. Using dataset-v2 with the v2 pipeline requires a new adapter that
   constructs the `HeteroData` graph (or the builder's expected files) from
   these CSVs. That adapter has **not** been written here.
2. **Index spaces differ.** Builder indices = feature-table row position
   (RNA/drug) and sorted-disease position (disease). Dataset-v2 `rna_id` /
   `drug_id` / `disease_id` are package-local and were renumbered between
   builds — never join across package versions by `rna_id` (see `DATA_CARD.md`).
3. **Node populations differ.** Builder RNA nodes = the 1,203 feature-table
   names (including, in v1 practice, non-human entries); dataset-v2 primary
   nodes = 29,953 human RNAs of which only 1,094 are feature-bearing, with
   non-human RNAs split into the supplementary files
   (`nodes_rna_nonhuman_supplementary.csv`,
   `edges_rna_drug_nonhuman_supplementary.csv`), which are **not** part of
   the primary release and have no builder counterpart.
4. **Edge attributes are dropped by the builder.** `phenotype_effect`,
   `pmid_list`, `n_evidence_rows`, `source`, `mapping_type`,
   `arm_ambiguous`, `locus_ambiguous` have no representation in the builder's
   `edge_index`-only graph.
5. **Disease keying differs in detail** (canonicalised `normalised_key` vs
   builder's lowercase-only key), and dataset-v2's 2,483 disease nodes include
   85 diseases with no edges, which the builder (deriving diseases from edges)
   would never create.
6. **Review/exclusion files have no builder slot:** `exclusions.csv`,
   `review_disease_synonyms.csv`, `review_drug_salts.csv`,
   `review_rna_drug_conflicts.csv`, `comparison_asmsg_clean.md`, and
   `build_dataset.py` / `build_stats.json` are provenance and curation
   artefacts for the dataset package itself, not pipeline inputs.
