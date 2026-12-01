# ASMSG Dataset v2 — Data Card

**Package:** `dataset-v2/` (all files newly built; no source file was modified or deleted)
**Builder:** `build_dataset.py` (seeded, SEED=42, deterministic; no hardcoded absolute paths)
**Reproduce:**
```
cd <this folder>
python build_dataset.py --repo ../asmsg-work/repo --out .
```
(Defaults already point at `../asmsg-work/repo` relative to the script. Python ≥3.10 with pandas, openpyxl, numpy. No `.pt`/pickle file is loaded — feature tables are read as `.npy` shapes + name CSVs only.)

## Purpose

Fixes the core defect of the original ASMSG graph build: association sources use **precursor** miRNA names (`hsa-mir-21`) while the RNA-FM feature table uses **mature** names (`hsa-miR-21-5p`). Exact matching therefore linked only **6 RNAs** to diseases, and the fuzzy prefix matcher used instead produced the inflated **46,722** figure with false / wrong-arm edges.

## Sources (from the GitHub clone, used read-only)

| Source | File | Version / rows | Licence |
|---|---|---|---|
| HMDD | `datasets/hmdd/alldata_v4.xlsx` | v4.0, 53,530 evidence rows | Academic use only |
| LncRNADisease | `datasets/lncrnadisease/website_alldata.tsv` | **version unverified (repo docs say v2.0; file structure consistent with v3.0)**, 25,440 rows | Cite-only (no explicit licence) |

> **LncRNADisease version — unresolved, labelled honestly.** The ASMSG repo docs (`datasets/README.md`, `datasets/Dataset_Details.md` §4) call this source "LncRNADisease v2.0". The shipped `website_alldata.tsv` itself carries **no version string or metadata**, and its column structure (including `Causality` and `Clinical Application`) is consistent with v3.0. The extracted zip (`zip-extract/`) was empty at fix time and contained no release notes. No evidence at hand resolves the conflict, so **neither version is asserted**: the builder and all outputs use the source label `LncRNADisease (version unverified: repo docs say v2.0; file structure consistent with v3.0)`.
| ncRNADrug | `datasets/ncrnadrug/DR_Curated.xlsx` only | 29,551 rows | **No licence found** — do not redistribute without checking |
| miRBase | `datasets/miRBase/mature.fa` + `hsa.gff3` | v23.1 (GRCh38), 1,857 precursor loci, 2,783 human mature accessions | Public domain |
| Features | `features/rna_features_rnafm.npy` (1203×640), `drug_features_chemberta.npy` (1354×384) + name CSVs | alignment reference only | — |

## Build steps

1. **Precursor→mature mapping** from miRBase `hsa.gff3` (`Derives_from`) validated against `mature.fa`: 1,857 precursor loci → mature products; plus **117 family stems** (e.g. `hsa-mir-1` → loci `hsa-mir-1-1/-2`) whose mature products are the accession-deduped union across numbered loci. Saved in `mapping_precursor_mature.csv` (**3,259 rows; 1,974 precursor names; 1,237 multi-product, 737 single-product**). A family stem is created **only** when stripping a trailing `-<digits>` locus number leaves a stem that itself contains a digit (the family identifier is numbered: `hsa-mir-125b-1` → `hsa-mir-125b`, `hsa-let-7a-1` → `hsa-let-7a`). An earlier build stripped `-<digits>` unconditionally, collapsing every plain numbered precursor (`hsa-mir-21`, `hsa-mir-100`, …) into a bogus `hsa-mir` pseudo-precursor with 2,088 fabricated rows (39% of the old table) — those rows are gone; the corrected table is a strict subset of the old one. 119 stems satisfy the locus rule; 2 of them are themselves real precursor names, leaving 117 genuinely new stems.
2. **Arm policy (primary release):** HMDD associations are precursor-level evidence. Each is expanded to **both mature arms** as separate edges with `arm_ambiguous=true`. An arm is never silently chosen. Single-product precursors and direct-symbol (LncRNADisease) edges carry `arm_ambiguous=false`. Family-mapped edges additionally carry `locus_ambiguous=true`.
3. **Guide-arm comparison:** miRBase files at hand contain **no guide/dominant-arm annotation**, so no guide arm is guessed. `guide_arm_comparison.csv` reports the only evidence-based unambiguous subset (single-product + direct-symbol edges: 24,770 edges / 16,831 RNAs) against the primary release (79,903 edges / 18,427 RNAs).
4. **Disease normalisation:** raw name preserved (`raw_names`); node key = lowercase, punctuation/whitespace-canonicalised. 28 raw-form groups collapsed only where canonical forms are identical. Likely synonym collisions are **flagged, never auto-merged** (`review_disease_synonyms.csv`). No MeSH/DOID mapping was applied — no reliable source file was at hand; `mesh_id`/`doid` are empty with `ontology_status=not_mapped…`.
5. **Species filter:** human only in the primary release. Non-human/viral rows (HMDD non-`hsa` prefixes; LncRNADisease and ncRNADrug non-*Homo sapiens*) are in `exclusions.csv` with reasons (**1,396 exclusion entries** in total, including unmapped precursors). **Node-level leak fixed:** 133 miRNA-style RNA nodes with a non-`hsa` species prefix (`mmu` 75, `rno` 16, `ebv` 8, `hsv2` 6, `kshv` 6, `pxy` 4, `hcmv` 4, `ssc` 3, `novel` 3, `bta` 2, `ggo` 2, `hsv1` 1, `cgr` 1, `ppy` 1, `sv40` 1) had entered via the feature-table backfill and mislabelled association symbols, all labelled `species="human_symbol"`; 109 of them carry RNA-FM features. They are now labelled truthfully by prefix, listed in `exclusions.csv`, and moved out of the primary release into `nodes_rna_nonhuman_supplementary.csv` + `edges_rna_drug_nonhuman_supplementary.csv` (62 deduped edges, 45 RNAs, from 64 raw rows). The two HMDD entries `14q32 cluster` / `C19MC cluster` are **human** clusters — their exclusion reason now correctly reads cluster membership (not an individual miRNA locus), not non-human.
6. **Drugs:** names kept as-is; salt/form groups (e.g. Imatinib vs Imatinib Mesylate — 5 groups) flagged in `review_drug_salts.csv` and via `salt_base_group`/`in_salt_group` on nodes; **both nodes kept, nothing merged**.
7. **RNA–drug edges:** ncRNADrug `Effect` (resistant 14,958 rows / sensitive 14,340 rows) kept as the edge attribute `phenotype_effect`; disease phenotype and condition preserved. **The same precursor→mature mapping policy as the disease side is now applied** (previously drug edges used precursor-style symbols as their own nodes): of 29,234 primary source rows, 3,506 resolved via an exact precursor locus and 164 via a family stem — **914 distinct source RNA names expanded** to mature products, both arms emitted with `arm_ambiguous=true` (2,910 arm-ambiguous edges), family expansions flagged `locus_ambiguous=true`; 25,564 rows stayed direct (already-mature names, non-miRNA symbols, or 315 precursor-style names with no miRBase mapping, kept as-is and counted in `build_stats.json`). Edges carry `source_rna_name`, `mapping_type`, `locus_ambiguous`, `arm_ambiguous` exactly as disease edges do. **1,683 (mature RNA, drug) pairs have conflicting phenotypes** (recomputed after expansion) — both kept as separate edges and listed in `review_rna_drug_conflicts.csv`, never collapsed.
8. **Dedup:** evidence rows are aggregated to one edge per (RNA, disease, source) / (RNA, drug, effect) with all PMIDs preserved as a sorted `pmid_list` and `n_evidence_rows` counting the underlying rows. Nothing is dropped silently.

## Counts (per-source rows → mapped → deduped)

| Stage | HMDD | LncRNADisease | ncRNADrug |
|---|---|---|---|
| Raw rows | 53,530 | 25,440 | 29,551 |
| Human rows | 53,352 | 24,851 | 29,298 |
| Rows used for edges | 49,660 mapped to mature (41,438 exact-locus + 8,222 family-locus) | 24,850 | 29,234 primary (25,564 direct + 3,506 exact-locus expansion + 164 family expansion); 64 non-human rows → supplementary |
| Deduped edges emitted | 57,691 (arm expansion) | 22,212 | 25,648 primary (incl. phenotype split + arm expansion) + 62 supplementary non-human |

**Nodes:** 29,953 RNA (1,094 with RNA-FM features — the feature table's remaining 109 entries are the non-human RNAs now in the supplementary file) · 1,473 drugs (1,354 with ChemBERTa features) · 2,483 diseases (from 2,513 raw name strings in the human-filtered union; the pre-filter union reported earlier was 2,550).

**Edges:** 79,903 RNA–disease (79,384 unique RNA–disease pairs; 55,133 arm-ambiguous, 24,770 unambiguous) · 25,648 RNA–drug (23,466 unique pairs; 2,910 arm-ambiguous). **Disease edges are set-identical to the pre-fix build under NAME-based comparison — NOT byte-identical** (verified by diffing (RNA, disease, source, source-RNA, mapping-type, flags, PMIDs) tuples compared by name: 0 added, 0 removed; `rna_id` values were renumbered between builds, so the files are not byte-identical. **Warning: never join across package versions by `rna_id`** — join by RNA name instead) — the family mapping is only consulted after a direct-locus miss, and no HMDD name ever resolved to the bogus `hsa-mir` stem, so fixing the mapping table changed no disease edge.

**Headline:** distinct RNAs with ≥1 disease edge = **18,427** (was **6** under the broken exact matching). Restricted to RNAs that actually have RNA-FM features — the population the model can use — it is **932 distinct RNAs / 47,192 unique pairs**. HMDD alone contributes 1,984 distinct mature miRNAs.

**Disease coverage:** 2,398 of 2,483 disease nodes (96.6%) have ≥1 edge; the rest lost their only rows to unmapped-precursor or species exclusions.

## On the old 46,722 figure

The fuzzy prefix matcher’s 46,722 cannot be trusted pair-by-pair: it attached precursor associations to whichever mature name shared a prefix, creating wrong-arm and cross-family false edges (an earlier verified audit found only 1,772 RNA–disease edges survived exact + 6-alias matching). Coincidentally, this build’s *verified, feature-aligned* unique-pair count (47,192) is of similar magnitude — but the composition is different and every pair here is traceable to a miRBase mapping + PMID list. Treat any overlap claim between the two sets as unproven until diffed pair-by-pair.

## Known limitations

- 3,692 HMDD human rows (576 precursor names, e.g. legacy letter-suffix names such as `hsa-mir-101a`) have no mapping in miRBase v23.1 and emit **no edges**; they are listed in `exclusions.csv`. Letter-suffix renames were deliberately not guessed.
- Arm ambiguity is inherent to precursor-level sources: 55,133 of 79,903 disease edges are `arm_ambiguous=true`. Models should either use both arms with the flag as a feature or restrict to the unambiguous subset.
- Diseases have no ontology IDs yet (flagged candidates only); synonym merging is pending MeSH/DOID curation.
- LncRNADisease symbols are used as-is (gene-symbol namespace, incl. circRNA host-gene style symbols); no sequence-based identity resolution was attempted.
- 315 precursor-style ncRNADrug RNA names have no miRBase mapping and remain as their own nodes/edges (counted in `build_stats.json` as `ncrnadrug_source_rnas_unmapped_precursor_style`); the non-human supplementary files are **not** part of the primary release and must not be merged into training data for a human model.
- ncRNADrug has no licence on record; HMDD is academic-only. Redistribution of this package must respect the strictest source terms.
- `asmsg_clean` (from fydp.zip) was profiled and **not** used as the base — see `comparison_asmsg_clean.md`.
