# ASMSG v2 — Results

An honest, paper-style record of the verified ASMSG v2 programme: dataset-v2, the leakage-safe training pipeline, the drug-bridge ablation grid, the FM-vs-similarity (GIP) comparison, and the PubMedBERT disease-feature re-test.

Every figure below is sourced from a persisted artefact. Each table carries a "Source:" line naming that artefact. Where a figure circulated in a brief disagreed with its source file, the file value is used here and the discrepancy is listed in §8.

No result in this document comes from a synthetic / smoke run. No run with the self-supervised (SSL) flag enabled was performed in this programme, and no SSL or contrastive-learning claim is made anywhere in this document (see §6 and §7).

---

## 1. Dataset summary

### 1.1 What was fixed

The original ASMSG graph build matched association sources, which use **precursor** miRNA names (e.g. `hsa-mir-21`), against an RNA-FM feature table indexed by **mature** names (e.g. `hsa-miR-21-5p`). Exact matching therefore linked only **6 RNAs** to diseases. The fuzzy prefix matcher used instead produced an inflated figure of **46,722**, with false / wrong-arm edges; an earlier verified audit found only 1,772 RNA–disease edges survived exact + 6-alias matching. Dataset-v2 rebuilds the mapping properly from miRBase and re-derives every edge from it.

Source: `dataset-v2/DATA_CARD.md` (§ Purpose, § On the old 46,722 figure)

### 1.2 Headline counts

| Quantity | Value |
|---|---|
| RNA–disease edges emitted (deduped per RNA, disease, source) | 79,903 |
| Unique RNA–disease pairs | 79,384 |
| Distinct RNAs with ≥1 disease edge | 18,427 |
| Arm-ambiguous disease edges (`arm_ambiguous=true`) | 55,133 |
| Unambiguous disease edges | 24,770 |
| RNA–drug edges emitted (primary release) | 25,648 |
| Unique RNA–drug pairs | 23,466 |
| Arm-ambiguous RNA–drug edges | 2,910 |
| (Mature RNA, drug) pairs with conflicting phenotypes, both kept | 1,683 |
| RNA nodes, total | 29,953 |
| RNA nodes with RNA-FM features | 1,094 |
| Drug nodes, total / with ChemBERTa features | 1,473 / 1,354 |
| Disease nodes | 2,483 |
| Disease nodes with ≥1 edge | 2,398 of 2,483 (96.6%) |
| Precursor→mature mapping rows / precursor names | 3,259 / 1,974 |
| Non-human / exclusion entries logged | 1,396 |

Source: `dataset-v2/DATA_CARD.md` (§ Build steps, § Counts)

### 1.3 Feature-aligned trainable subset

The model can only use RNAs that have RNA-FM features. Restricted to that population:

| Quantity | Value |
|---|---|
| Distinct RNAs with a disease edge **and** an RNA-FM feature | 932 |
| Unique RNA–disease pairs in that subset | 47,192 |
| Graph nodes (adapter graph) | RNA 1,094 · drug 1,354 · disease 2,483 |
| Unique RNA–drug pairs retained in the graph | 7,232 |
| RNAs with ≥1 RNA–drug edge in the graph | 1,085 |
| Diseases with ≥1 retained edge in the graph | 2,163 |

The 47,192 figure is of similar magnitude to the old 46,722, but the composition is different and every pair here is traceable to a miRBase mapping plus a PMID list. Any overlap claim between the two sets is unproven until diffed pair-by-pair.

Source: `dataset-v2/DATA_CARD.md` (§ Counts, Headline); `v2/ADAPTER_V2.md`
(§ Population decision, § Every exclusion count)

### 1.4 Arm policy

HMDD associations are precursor-level evidence. Under the primary release policy each is expanded to **both mature arms** as separate edges, with `arm_ambiguous=true`. An arm is never silently chosen. Single-product precursors and direct-symbol (LncRNADisease) edges carry `arm_ambiguous=false`. Family-mapped edges additionally carry `locus_ambiguous=true`. The same precursor→mature policy is applied on the drug side. miRBase files at hand contain no guide / dominant-arm annotation, so no guide arm is guessed; a guide-arm comparison file reports only the evidence-based unambiguous subset (24,770 edges / 16,831 RNAs) against the primary release (79,903 edges / 18,427 RNAs).

Source: `dataset-v2/DATA_CARD.md` (§ Build steps 2–3, 7)

### 1.5 Sources and licences

| Source | Version / rows | Licence / terms as recorded |
|---|---|---|
| HMDD (`alldata_v4.xlsx`) | v4.0, 53,530 evidence rows | Academic use only |
| LncRNADisease (`website_alldata.tsv`) | 25,440 rows; **version unverified** — repo docs say v2.0, file structure consistent with v3.0; neither is asserted | Cite-only (no explicit licence) |
| ncRNADrug (`DR_Curated.xlsx` only) | 29,551 rows | **No licence found** — do not redistribute without checking |
| miRBase (`mature.fa` + `hsa.gff3`) | v23.1 (GRCh38), 1,857 precursor loci, 2,783 human mature accessions | Public domain |
| Features | RNA-FM `rna_features_rnafm.npy` (1203×640); ChemBERTa `drug_features_chemberta.npy` (1354×384) | Alignment reference only |

Redistribution of the dataset-v2 package must respect the strictest source terms. Disease nodes have no ontology IDs: no MeSH/DOID mapping was applied, likely synonym collisions are flagged in `review_disease_synonyms.csv` and never auto-merged, and `mesh_id` / `doid` are empty with `ontology_status=not_mapped…`.

Source: `dataset-v2/DATA_CARD.md` (§ Sources, § Build steps 4–6)

---

## 2. Protocol

### 2.1 Graph and model

- Heterogeneous graph: node types `rna` / `drug` / `disease`; edge types `(rna, associates_with, disease)` and `(rna, interacts_with, drug)`, plus reverse edges. Edges are de-duplicated to unique pairs before splitting.
- Model: HeteroSAGE, 2 layers, hidden 128, dropout 0.3, link head. RNA 640→128, drug 384→128, disease 128→128 in the FM arm.
- Training: AdamW, lr 0.005, weight decay 0.0001, up to 100 epochs, patience 15, early stopping on validation AUPR.
- Disease features in the main grid: seeded `randn` (seed 42, dim 128), because dataset-v2 ships no disease features and the legacy `sd.csv` matrix is headerless and label-less, so its rows cannot be aligned to named diseases. This is logged in the adapter `build_stats.json`. The PubMedBERT arm (§4.5) replaces these with real features (dim 768).

Source: `v2/README_ADDENDUM.md`; `v2/ADAPTER_V2.md`;
`v2/configs/pilot_seed42.yaml`; `v2/configs/dataset_v2.yaml`

### 2.2 Leakage-safe splits

- Splits are made **after** de-duplication and are **pair-disjoint**: train ∩ val = train ∩ test = val ∩ test = 0 for RNA–disease pairs, verified by set comparison on the persisted split JSONs for all runs, not from logs.
- **Validation and test edges are removed from message passing.** The message-passing graph is built only from the train split (and, when the bridge is on, the train RNA–drug split).
- Splits are **persisted per seed** under `outputs/splits/seed<N>/` (and per-run `splits/` directories), so every reported run can be re-checked against the exact split it used.
- In `cold_rna`, held-out RNAs are also forced out of the RNA–drug train split, and training negatives are masked so held-out nodes never appear in them. Verified: 186 held-out RNA nodes per seed, 0 leaked RNA–disease or RNA–drug train edges touching a held-out RNA, every seed.
- In `cold_disease`, 432 diseases are held out per seed (216 validation + 216 test). Verified: 0 RNA–disease train edges touching a held-out disease, every run.

Source: `v2/outputs/grid/phase3_verification_report.md` (§3);
`v2/outputs/grid/cold_rna_fillin_verification_report.md` (§ Check 3); `v2/outputs/diseasebert/verifier_report.md` (Check 2)

### 2.3 Regimes

| Regime | Definition | Interpretation |
|---|---|---|
| `random` | Pairs split at random | **Transductive**: test RNAs and diseases also appear in training edges. Not a cold-start result. |
| `cold_rna` | All pairs of held-out RNAs go to val/test | Inductive over RNAs |
| `cold_disease` | All pairs of held-out diseases go to val/test | Inductive over diseases |
| `both_cold` | RNA and disease holdouts simultaneously; every test pair is (held-out RNA × held-out disease) | Hardest regime; mixed pairs are excluded and accounted for |

Source: `v2/README_ADDENDUM.md` (§ Honest regime labelling);
`v2/src/both_cold_splits.py` via config notes in `v2/configs/grid/`; `v2/outputs/diseasebert/verifier_report.md` (Check 2)

### 2.4 Drug-bridge conditions and the randomised control

The "drug bridge" is the RNA–drug relation included in message passing.

| Condition | Message passing |
|---|---|
| `on` | Real train RNA–drug edges (5,786 for random / cold_disease; 4,673–4,769 for cold_rna / both_cold, per seed) |
| `off` | 0 drug edges |
| `randomised` | Degree-matched rewiring of the real train RNA–drug edges |

The randomised control is the decisive comparison. It was independently recomputed from the persisted rewired files for every randomised run: RNA-side and drug-side degree sequences match the real train set exactly (max deviation 0), duplicate rewired edges = 0, edge count = the on-mode train count for the same seed, and overlap with the real full RNA–drug set is at chance level only (2,462–2,515 observed vs ~2,546–2,563 expected). So `randomised` preserves drug-node topology and degree structure while destroying the real RNA–drug semantics.

Source: `v2/outputs/grid/phase3_verification_report.md` (§4);
`v2/outputs/grid/cold_rna_fillin_verification_report.md` (§ Check 2); `v2/outputs/diseasebert/verifier_report.md` (Check 3)

### 2.5 Similarity (GIP) arm

In the phase-2 similarity arm, node features come from a per-seed similarity graph built **from that seed's persisted train split only**: RNA GIP features (dim 2483 in the seed-42 config), disease GIP features (dim 1094), drug ChemBERTa features unchanged (dim 384). Because the GIP features are computed per split from train edges only, no validation or test edge contributes to them. One factor is changed against the FM reference (features only); regime, bridge (`on`), and hyperparameters are identical.

Source: `v2/configs/phase2/similarity_random_on_seed42.yaml` (header note);
`v2/outputs/phase2/phase2_summary.csv`

### 2.6 Negatives and metrics

- Negative sampling: **uniform**, ratio **1** (`neg_ratio: 1`), with independent per-split RNG streams and an asserted pairwise-disjointness check across train / val / test negative sets.
- AUC and AUPR are global (sklearn `roc_auc_score` / `average_precision_score` over all test rows).
- Hits@10 and MRR are per query: each positive is ranked against that query RNA's own negatives, rank = (# negatives strictly above) + 0.5·(# tied) + 1; Hits@k is the fraction of a query's positives with rank ≤ k, macro-averaged over queries; MRR is the mean reciprocal rank.
- **Hits@50 and Recall@50 are not presented as evidence.** In this codebase Recall@50 is literally the same quantity as Hits@50, and at `neg_ratio 1` each query has only about as many negatives as positives, so a rank ≤ 50 is structurally almost guaranteed. Their values are ~1.0000 in the random and cold_disease cells and 0.9723 ± 0.0102 for cold_rna `on`. They are recorded in the source CSVs for completeness only.

Source: `v2/README_ADDENDUM.md`; `v2/outputs/grid/phase3_verification_report.md`
(§§ Definitions, 5); `v2/configs/pilot_seed42.yaml`

### 2.7 Verification

All headline numbers below were independently recomputed by verifiers who did not run the training, from the saved `test_predictions` CSVs, split JSONs, `bridge_info` JSONs and rewired edge files:

- Grid (35 runs): max |ΔAUC| = 6.3e-5, max |ΔAUPR| = 1.09e-3, max |ΔHits@10| = 3.9e-4, max |ΔMRR| = 1.98e-3 vs `results.json`; `num_queries` matched in 35/35. Residual differences are consistent with predictions being saved at 6 decimal places, which creates ties.
- Cold-RNA fill-in (10 runs): max differences ≤ 0.0031 per metric, an order of magnitude below seed-to-seed std, same 6-decimal explanation.
- DiseaseBERT (25 runs): max |ΔAUC| = 1.37e-05, max |ΔAUPR| = 2.14e-05, max |ΔHits@10| = 0.0, max |ΔMRR| = 1.01e-03.

Source: `v2/outputs/grid/phase3_verification_report.md` (§§1–2);
`v2/outputs/grid/cold_rna_fillin_verification_report.md` (§ Check 1); `v2/outputs/diseasebert/verifier_report.md` (Check 1)

---

## 3. Results — pilot

Single seed (42), `random` regime, bridge ON, FM features, `randn` disease features. 658 test queries. Runtime 127.2 s. A single-seed run has **no variance estimate**; it is a pipeline check, not a headline result.

| Metric | Value |
|---|---|
| AUC | 0.8716 |
| AUPR | 0.8841 |
| Hits@10 | 0.9832 |
| MRR | 0.8446 |

Full precision in the source file: AUC 0.8716365348163302, AUPR 0.8840666683440024, Hits@10 0.9832153505665765, MRR 0.8445567196399996. Hits@50 / Recall@50 = 1.0 in the same file and are not evidence (§2.6).

Source: `v2/outputs/pilot_seed42/results.json`

---

## 4. Results — main programme

All cells in §4.1–§4.5 are mean ± sample std (ddof=1) over 5 seeds {42, 43, 44, 45, 46}, unless stated otherwise.

### 4.1 Full grid: random and cold_disease (FM features, `randn` disease features)

| Regime | Bridge | n | AUC | AUPR | Hits@10 | MRR |
|---|---|---|---|---|---|---|
| random | on | 5 | 0.8720 ± 0.0056 | 0.8855 ± 0.0047 | 0.9823 ± 0.0022 | 0.8422 ± 0.0076 |
| random | off | 5 | 0.8744 ± 0.0030 | 0.8868 ± 0.0041 | 0.9831 ± 0.0009 | 0.8456 ± 0.0064 |
| random | randomised | 5 | 0.8743 ± 0.0042 | 0.8874 ± 0.0044 | 0.9834 ± 0.0013 | 0.8457 ± 0.0084 |
| cold_disease | on | 5 | 0.2840 ± 0.2282 | 0.4001 ± 0.1331 | 0.8239 ± 0.0745 | 0.3404 ± 0.1194 |
| cold_disease | off | 5 | 0.2181 ± 0.0931 | 0.3540 ± 0.0329 | 0.7961 ± 0.0273 | 0.2920 ± 0.0292 |
| cold_disease | randomised | 5 | 0.3067 ± 0.2521 | 0.4107 ± 0.1526 | 0.8261 ± 0.0829 | 0.3477 ± 0.1434 |

Reading: in `random`, ON is marginally **below** both controls on all four metrics; gaps (~0.002–0.003) are within seed std. In `cold_disease`, ON does not beat RANDOMISED on any metric, and the pooled metrics themselves are a composition artefact — see §4.4.

Source: `v2/outputs/grid/grid_summary.csv`;
`v2/outputs/grid/phase3_verification_report.md` (§5)

### 4.2 Full grid: cold_rna (FM features, `randn` disease features)

The original grid contained only the ON cell for cold_rna. The OFF and RANDOMISED cells were filled in later, on splits verified identical to the ON runs seed by seed (93 queries per run; pos/neg counts matched across all three conditions).

| Bridge | n | AUC | AUPR | Hits@10 | MRR |
|---|---|---|---|---|---|
| on | 5 | 0.887810 ± 0.013950 | 0.900182 ± 0.012131 | 0.883797 ± 0.022654 | 0.713413 ± 0.033120 |
| off | 5 | 0.888727 ± 0.013071 | 0.900816 ± 0.011438 | 0.883107 ± 0.022916 | 0.715292 ± 0.033350 |
| randomised | 5 | 0.888287 ± 0.012492 | 0.900342 ± 0.010684 | 0.882184 ± 0.020833 | 0.713226 ± 0.033168 |

Reading: ON − OFF = AUC −0.0009, AUPR −0.0006, Hits@10 +0.0007, MRR −0.0019. ON − RANDOMISED = AUC −0.0005, AUPR −0.0002, Hits@10 +0.0016, MRR +0.0002. Every difference is ≤ 0.002, i.e. 0.01–0.14 of one seed-to-seed standard deviation.

Source: ON row — `v2/outputs/grid/grid_summary.csv`;
OFF and RANDOMISED rows and differences — `v2/outputs/grid/cold_rna_fillin_verification_report.md` (§ Check 4, § Check 5)

### 4.3 FM vs GIP similarity features (random regime, bridge ON)

| Arm | n | AUC | AUPR | Hits@10 | MRR |
|---|---|---|---|---|---|
| FM (RNA-FM features), grid reference | 5 | 0.872026 ± 0.005618 | 0.885562 ± 0.004774 | 0.982308 ± 0.002199 | 0.842585 ± 0.008334 |
| GIP similarity features | 5 | 0.871115 ± 0.031319 | 0.884090 ± 0.024050 | 0.982628 ± 0.009784 | 0.831572 ± 0.026286 |

Reading: a tie on accuracy. FM AUC 0.872026 vs GIP 0.871115 (difference 0.0009); AUPR, Hits@10 likewise within noise. The material difference is spread: FM AUC std 0.005618 vs GIP 0.031319 — FM is roughly 5–6× tighter across seeds. FM's advantage here is variance / stability, not accuracy.

Note: the FM reference row in this file differs trivially from §4.1 (AUC mean 0.872026 vs 0.872020, MRR 0.842585 vs 0.842188) because the two aggregations were recomputed independently; the difference is immaterial to every comparison. See §8.

Source: `v2/outputs/phase2/phase2_summary.csv`
(rows `fm_random_on_grid_reference`, `similarity_random_on`)

### 4.4 Why the `randn`-feature cold_disease pooled metrics cannot be read at face value

Established by the phase-3 verifier from the artefacts:

1. Held-out diseases have pure-noise feature vectors (`randn`, dim 128) and zero training edges. There is no learnable signal distinguishing one held-out disease from another.
2. Test positives touch only the 216 test-held diseases per seed (3,813–5,912 positives), but per-query test negatives are drawn from **all** diseases: only ~17% (659–1,040) are held-out diseases, ~65–70% (2,644–4,111) are train (warm) diseases.
3. The model scores warm diseases high regardless of the query, so pooled AUC — cold positives pooled against mostly warm negatives — is mechanically driven far below 0.5. In low-AUC seeds, mean score for positives ≈ mean score for held-out-disease negatives (e.g. on/seed44: 0.005 vs 0.004) while train-disease negatives score 0.34–0.67.
4. The diagnostic AUC restricted to **cold-vs-cold** (positives vs held-out-disease negatives only) is **0.42–0.52 across all 15 cold_disease runs — chance**.
5. Seed 43 is not a success case: its score scale collapses (positives ≈ 0.45, warm negatives ≈ 0.45), the warm-negative penalty largely disappears, pooled AUC rises (on 0.690, off 0.384, randomised 0.755), while its cold-vs-cold AUC stays at chance (0.455–0.463). Seed-to-seed spread (std 0.09–0.25) is dominated by this score-scale behaviour.

Conclusion for this arm: nothing about drug-bridge efficacy, and nothing about cold-disease prediction skill, can be concluded from the `randn`-feature cold_disease regime as constructed.

Source: `v2/outputs/grid/phase3_verification_report.md` (§6)

### 4.5 Both-cold with `randn` disease features (phase 2)

| Arm | n | AUC | AUPR | Hits@10 | MRR |
|---|---|---|---|---|---|
| both_cold, bridge on | 5 | 0.234354 ± 0.129305 | 0.364205 ± 0.052202 | 0.804314 ± 0.069701 | 0.311393 ± 0.061796 |

This cell has bridge ON only — no OFF or RANDOMISED both-cold cell exists in phase 2 — so no bridge comparison is possible here. The pooled AUC is subject to the same warm-negative composition artefact as §4.4, compounded by cold RNAs as well.

Source: `v2/outputs/phase2/phase2_summary.csv` (row `both_cold_on`)

### 4.6 DiseaseBERT re-test: real (PubMedBERT) disease features

Disease features replaced with PubMedBERT embeddings of disease **name text** (dim 768; graph checked: disease_dim 768, RD pairs 47,192, RG pairs 7,232). 25 runs: cold_disease × {on, off, randomised}, both_cold × {on}, random × {on}, 5 seeds each. All other settings match the grid.

**Pooled metrics (recomputed):**

| Regime | Bridge | n | AUC | AUPR | Hits@10 | MRR |
|---|---|---|---|---|---|---|
| cold_disease | on | 5 | 0.4344 ± 0.2312 | 0.4668 ± 0.1655 | 0.8681 ± 0.0715 | 0.4258 ± 0.1720 |
| cold_disease | off | 5 | 0.5021 ± 0.2058 | 0.5118 ± 0.1414 | 0.8939 ± 0.0713 | 0.4702 ± 0.1196 |
| cold_disease | randomised | 5 | 0.4442 ± 0.2318 | 0.4720 ± 0.1756 | 0.8696 ± 0.0771 | 0.4300 ± 0.1851 |
| both_cold | on | 5 | 0.5470 ± 0.2346 | 0.5329 ± 0.1574 | 0.9080 ± 0.0837 | 0.4835 ± 0.1323 |
| random | on | 5 | 0.8603 ± 0.0054 | 0.8754 ± 0.0046 | 0.9797 ± 0.0020 | 0.8313 ± 0.0113 |

Per-seed pooled AUC, both_cold ON: 0.5922; 0.8098; 0.7145; 0.3716; 0.2467 — i.e. a 0.25–0.81 range across seeds, consistent with the ± 0.2346 std.

Source: `v2/outputs/diseasebert/verifier_summary.csv`;
`v2/outputs/diseasebert/verifier_report.md` (Check 4, Check 6)

**Cold-vs-cold diagnostic (cold_disease only):** pooled AUC of test positives against only those test negatives whose candidate disease is in the test-held disease slice (331–515 negatives kept of 3,813–5,912 per run; the union-of-held variant is within ±0.01 of these values).

| Bridge | Per-seed AUC | Mean ± std |
|---|---|---|
| on | 0.6373, 0.7918, 0.6921, 0.6606, 0.7634 | **0.7090 ± 0.0663** |
| off | 0.6583, 0.4229, 0.7129, 0.3580, 0.7703 | 0.5845 ± 0.1829 |
| randomised | 0.6329, 0.7885, 0.6965, 0.6633, 0.7030 | **0.6968 ± 0.0584** |

Cold-vs-cold AUPR (~0.96) is prevalence-inflated — ~92% positives after filtering — and is not evidence; AUC is the measure. With `randn` features the same diagnostic was ~0.42–0.52 (chance).

Source: `v2/outputs/diseasebert/verifier_report.md` (Check 5);
`v2/outputs/diseasebert/verifier_summary.csv` (`cold_vs_cold_AUC_mean` / `cold_vs_cold_AUC_std` columns)

**Against the `randn` baselines:**

| Cell | PubMedBERT | `randn` baseline |
|---|---|---|
| cold_disease ON, pooled AUC | 0.4344 ± 0.2312 | 0.2840 ± 0.2282 |
| cold_disease OFF, pooled AUC | 0.5021 ± 0.2058 | 0.2181 ± 0.0931 |
| cold_disease RANDOMISED, pooled AUC | 0.4442 ± 0.2318 | 0.3067 ± 0.2521 |
| both_cold ON, pooled AUC | 0.5470 ± 0.2346 | 0.2344 ± 0.1293 |
| random ON, AUC / AUPR | 0.8603 ± 0.0054 / 0.8754 | 0.8720 ± 0.0056 / 0.8855 |

The warm `random` regime survived the feature swap with tight seed spread, at a small cost (~ −0.012 AUC, ~ −0.010 AUPR): the sanity check is intact.

Source: `v2/outputs/diseasebert/verifier_report.md` (Check 6, Verdicts iii)

---

## 5. Conclusions

Stated plainly, and only as far as the verified artefacts support:

1. **The drug bridge shows no benefit over a degree-matched randomised bridge in any regime tested.** Random: ON is marginally below both OFF and RANDOMISED on all four headline metrics (§4.1). Cold-RNA: all ON-vs-control differences are ≤ 0.002, indistinguishable from seed noise (§4.2). Cold-disease with `randn` features: ON does not beat RANDOMISED, and the regime's pooled metrics are an artefact in any case (§§4.1, 4.4). Cold-disease with PubMedBERT features: ON vs RANDOMISED is pooled Δ −0.010 and cold-vs-cold Δ +0.012, with paired per-seed cold-vs-cold differences mostly ≤ 0.005 (§4.6).
2. **Topology-vs-semantics nuance (cold-vs-cold diagnostic, PubMedBERT arm).** ON (0.7090 ± 0.0663) is above OFF (0.5845 ± 0.1829), but ON is essentially equal to RANDOMISED (0.6968 ± 0.0584). So what little effect exists in that diagnostic is carried by **generic drug-node topology** — having drug nodes of the right degree structure in message passing — **not by drug semantics** (the real RNA–drug associations). A claim that the real drug associations help is not supported.
3. **FM features tie GIP similarity features on the random regime.** AUC 0.872026 ± 0.005618 (FM) vs 0.871115 ± 0.031319 (GIP). FM's advantage is variance / stability across seeds, not accuracy (§4.3).
4. **Real disease features restore cold-disease discrimination — on the artefact-free measure.** With PubMedBERT name-text features, cold-vs-cold AUC rises from chance (~0.42–0.52 with `randn` features) to 0.7090 ± 0.0663 (ON), above 0.63 in every seed. The model genuinely discriminates among unseen diseases using these features.
5. **Pooled cold metrics remain limited by cross-temperature calibration, not ranking.** Pooled cold_disease AUC with PubMedBERT features is still below chance (ON 0.4344 ± 0.2312): scores for held-out diseases remain systematically miscalibrated against warm-disease negatives. The pooled artefact was reduced, not fixed. Pooled and cold-vs-cold numbers must therefore be reported together (§§4.4, 4.6).
6. **Both-cold remains hard.** Even with real disease features, both_cold pooled AUC is 0.5470 ± 0.2346 — near chance on average, with a per-seed range of 0.2467–0.8098 (§4.6). With `randn` features it was 0.234354 ± 0.129305 (§4.5).

---

## 6. Limitations

1. **Disease features are name-text only.** The PubMedBERT arm embeds the disease name; there are no definitions, no ontology structure, and no MeSH/DOID mapping (dataset-v2 diseases are explicitly not mapped). Any generalisation attributed to these features is generalisation from names.
2. **Hits@50 / Recall@50 are structurally trivial at `neg_ratio 1`** and are identical to each other by construction in this codebase. They are not evidence of skill in any regime (§2.6).
3. **Both-cold test sets are small and high-variance.** Test positives per seed are in the low hundreds (362–644 range reported for the both-cold splits), pooled AUC std is 0.1293 (`randn` arm) and 0.2346 (PubMedBERT arm), and single seeds range from below chance to 0.81. Means over 5 seeds in this regime should be read with that spread attached.
4. **Single dataset family.** All results derive from one graph built from HMDD + LncRNADisease (RNA–disease) and ncRNADrug (RNA–drug), with miRBase mapping. No external dataset, and no second graph family, was tested.
5. **No SSL runs were performed.** The v2 model code has an `ssl` flag (edge-dropout views + InfoNCE, off by default), and every config used in this programme sets `ssl: false`. There are no SSL-on runs, so no statement about SSL or contrastive learning — positive or negative — can be made from this programme.
6. **Cold-disease pooled metrics are calibration-limited.** As shown in §§4.4 and 4.6, pooled cold_disease AUC/AUPR mix cold positives with mostly warm negatives and are dominated by score-scale behaviour. The cold-vs-cold diagnostic must be reported alongside them; neither number alone describes cold-disease performance.
7. **The pilot is single-seed.** Seed 42 only, no variance estimate (§3). It should not be quoted without the 5-seed grid (§4.1), whose random / ON cell it matches closely.
8. **Arm ambiguity is inherent to the data.** 55,133 of 79,903 disease edges are `arm_ambiguous=true` because the source evidence is precursor-level. Models either use both arms with the flag available, or restrict to the unambiguous subset; neither choice removes the underlying ambiguity.
9. **Feature-aligned population is a small subset.** Only 932 of the 18,427 RNAs with a disease edge have RNA-FM features and enter training (§1.3). Results describe that subset, not the full association graph.

Source: `dataset-v2/DATA_CARD.md` (§ Known limitations);
`v2/outputs/grid/phase3_verification_report.md` (§§5–6); `v2/outputs/diseasebert/verifier_report.md` (Checks 4–5); `v2/configs/pilot_seed42.yaml` and all grid / phase2 / diseasebert configs (`ssl: false` throughout)

---

## 7. Reproducibility

### 7.1 Environment and artefacts (local layout)

All paths below are relative to the ASMSG v2 work tree (`asmsg-work/v2/` locally; dataset in the sibling `dataset-v2/` folder).

- Adapter graph: `outputs/dataset_v2/asmsg_hetero_graph_dataset_v2.pt`, with `build_stats.json`, node-order CSVs and edge-attribute sidecars in the same directory. (Binary `.pt` / `.npy` artefacts are noted by existence and shape only; their contents were not inspected for this document.)
- Similarity graphs: `outputs/phase2_similarity/random_seed<N>/`
- PubMedBERT graph: `outputs/disease_features_pubmedbert/asmsg_hetero_graph_diseasebert.pt`
- Run outputs: `outputs/pilot_seed42/`, `outputs/grid/<regime>_<bridge>_seed<N>/`, `outputs/phase2/<arm>_seed<N>/`, `outputs/diseasebert/<regime>_<bridge>_seed<N>/`, each with `results.json`, saved test predictions and `splits/`.
- Aggregates: `outputs/grid/grid_summary.csv`, `outputs/phase2/phase2_summary.csv`, `outputs/diseasebert/verifier_summary.csv`.

### 7.2 Exact commands

Dataset build (from the dataset-v2 folder; seeded, SEED=42, deterministic):

```bash
cd dataset-v2
python build_dataset.py --repo ../asmsg-work/repo --out .
```

Adapter build (dataset-v2 → training graph):

```bash
python src/graph/build_graph_from_dataset_v2.py \
    --dataset-dir <path-to-dataset-v2> --features-dir <path-to-repo/features> \
    --out-dir outputs/dataset_v2
```

Pilot (seed 42, random, bridge ON):

```bash
python src/train.py --config configs/pilot_seed42.yaml \
    --graph outputs/dataset_v2/asmsg_hetero_graph_dataset_v2.pt
```

Full grid and cold-RNA fill-in (one config per regime × bridge × seed; manifests in `configs/grid/grid_manifest.csv` and `configs/grid/cold_rna_controls_manifest.csv`):

```bash
python src/train_v2_ablation.py --config configs/grid/<regime>_<bridge>_seed<N>.yaml
# e.g.
python src/train_v2_ablation.py --config configs/grid/random_on_seed42.yaml
python src/train_v2_ablation.py --config configs/grid/cold_rna_randomised_seed42.yaml
```

Phase 2 (FM-vs-GIP similarity arm and both-cold, `randn` features):

```bash
python src/train_phase2.py --config configs/phase2/similarity_random_on_seed<N>.yaml
python src/train_phase2.py --config configs/phase2/both_cold_on_seed<N>.yaml
```

DiseaseBERT re-test:

```bash
python src/train_phase2.py --config configs/diseasebert/cold_disease_on_seed<N>.yaml
python src/train_phase2.py --config configs/diseasebert/cold_disease_off_seed<N>.yaml
python src/train_phase2.py --config configs/diseasebert/cold_disease_randomised_seed<N>.yaml
python src/train_phase2.py --config configs/diseasebert/both_cold_on_seed<N>.yaml
python src/train_phase2.py --config configs/diseasebert/random_on_seed<N>.yaml
```

General v2 entry point (original builder graph, for reference):

```bash
python src/graph/build_hetero_graph_v2.py --data-dir . --out-dir outputs
python src/train.py --config configs/default.yaml
```

Source: `dataset-v2/DATA_CARD.md` (§ Reproduce); `v2/ADAPTER_V2.md`
(§ How train.py consumes it); `v2/README_ADDENDUM.md` (§ Run locally); config header notes in `v2/configs/phase2/*.yaml` and `v2/configs/diseasebert/*.yaml`, which name the exact runner per arm

### 7.3 Common protocol settings

- Seeds: **{42, 43, 44, 45, 46}** for every 5-seed cell; pilot is seed 42 only. `data_seed: 42` in all configs.
- Hyperparameters (all arms unless a config states otherwise): epochs 100, patience 15, hidden 128, dropout 0.3, lr 0.005, weight_decay 0.0001, val_frac 0.1, test_frac 0.1, neg_strategy uniform, neg_ratio 1, `ssl: false`, `gated_fusion: false`.
- Feature dims by arm: FM arm — RNA 640, drug 384, disease 128 (`randn`); GIP arm — RNA 2483, drug 384, disease 1094 (seed-42 config values); PubMedBERT arm — RNA 640, drug 384, disease 768.
- Config trees: `configs/pilot_seed42.yaml`, `configs/dataset_v2.yaml`, `configs/grid/*.yaml` (+ `grid_manifest.csv`, `cold_rna_controls_manifest.csv`, `both_cold_manifest.csv`), `configs/phase2/*.yaml`, `configs/diseasebert/*.yaml` (+ `diseasebert_manifest.csv`). Grid / phase2 / diseasebert configs are generated from the pilot config and state, in their headers, that only regime / seed / bridge / graph / dims / output_dir differ.

Source: `v2/configs/pilot_seed42.yaml`; `v2/configs/grid/*.yaml`;
`v2/configs/phase2/*.yaml`; `v2/configs/diseasebert/*.yaml`

### 7.4 GitHub layout

The v2 pipeline files were pushed, additions-only, to the ASMSG repository on branch **`v2-pipeline`** (25/25 files; `main` untouched). The local work tree mirrors that layout: `src/` (including `train.py`, `train_v2_ablation.py`, `train_phase2.py`, `graph/`, `models/`, `features_similarity/`), `configs/`, `tests/`, and the docs `README_ADDENDUM.md` / `ADAPTER_V2.md` at the v2 root. Dataset-v2 is a separate package (`dataset-v2/`, with `build_dataset.py` and `DATA_CARD.md`) and is not part of the training-repo branch.

---

## 8. Discrepancies found during writing

Figures in the commissioning brief for this document were checked against the source files. The following disagreed; **the file values are used throughout this document**:

1. **DiseaseBERT cold_disease pooled AUC.** Brief: 0.660 ± 0.095. File (`verifier_summary.csv`): ON 0.4344 ± 0.2312, OFF 0.5021 ± 0.2058, RANDOMISED 0.4442 ± 0.2318. No cell in the file matches 0.660 ± 0.095.
2. **DiseaseBERT cold-vs-cold diagnostic, mean ± std (ON).** Brief: 0.709 ± 0.022. File: **0.7090 ± 0.0663** — mean agrees, std does not.
3. **DiseaseBERT cold-vs-cold, ON vs OFF.** Brief: 0.712 vs 0.662. File: ON **0.7090**, OFF **0.5845**. The qualitative ordering (ON > OFF) survives; both brief values are wrong, OFF substantially so.
4. **DiseaseBERT cold-vs-cold, RANDOMISED.** Brief: 0.708. File: **0.6968 ± 0.0584**.
5. **DiseaseBERT both_cold pooled AUC.** Brief: 0.547 ± 0.051. File: **0.5470 ± 0.2346** — mean agrees, std does not (the file std is ~4.6× the brief std, and the per-seed range 0.2467–0.8098 confirms the larger spread).
6. **FM reference aggregation, minor.** `phase2_summary.csv` FM row (AUC 0.872026 ± 0.005618, MRR 0.842585 ± 0.008334) differs trivially from `grid_summary.csv` random/ON (AUC 0.872020 ± 0.005607, MRR 0.842188 ± 0.007621). Both are independent recomputations of the same runs; the difference is immaterial and is noted in §4.3 rather than silently harmonised.

Figures in the brief that **did** verify exactly: the pilot (AUC 0.8716 / AUPR 0.8841, §3); the random-regime grid (§4.1); FM vs GIP (FM 0.8720 ± 0.0056 vs GIP 0.8711 ± 0.0313, §4.3); both-cold with `randn` features (0.2344 ± 0.1293, §4.5); and the dataset headline counts (§1).
