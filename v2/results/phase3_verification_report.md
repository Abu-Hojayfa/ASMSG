# ASMSG Full Grid — Phase-3 Independent Verification & Aggregation

Verifier: independent Phase-3 verifier (did not run training). Method: recomputed everything from persisted artefacts (test_predictions CSVs, split JSONs, bridge_info JSONs, rewired edge files) with sklearn 1.9.1 / pandas in `../venv`. No run outputs modified; new files only: this report + `grid_summary.csv`.

Definitions: AUC/AUPR = global sklearn `roc_auc_score` / `average_precision_score` over all test rows (label 1 = test positives, 0 = per-query test negatives). Ranking metrics use the exact `src/evaluate.py:metrics_per_query` definition: per query RNA, each positive's rank among that RNA's own negatives = (#neg strictly above) + 0.5·(#neg tied) + 1; Hits@k = fraction of a query's positives with rank ≤ k, macro-averaged over queries; MRR = mean 1/rank likewise. NOTE: in this codebase Recall@50 is literally the same quantity as Hits@50 (evaluate.py returns hits50 for both) — they are identical in every run, verified.

## 1. Spot-recompute (done for ALL 35 runs; required spot set shown)

results.json DOES contain Hits@10/Hits@50/Recall@50/MRR per run, so all metrics below were verified against it (none had to be sourced de novo).

| run | AUC json → recomputed (Δ) | AUPR json → recomputed (Δ) | Hits@10 json → recomp (Δ) | MRR json → recomp (Δ) | verdict |
|---|---|---|---|---|---|
| random_on_seed42 | 0.871684 → 0.871683 (4e-7) | 0.884193 → 0.884192 (1e-6) | 0.983088 → 0.983088 (0) | 0.844250 → 0.844250 (0) | MATCH |
| random_off_seed42 | 0.871409 → 0.871409 (9e-8) | 0.883516 → 0.883516 (2e-7) | 0.983722 → 0.983722 (0) | 0.844770 → 0.844770 (8e-8) | MATCH |
| random_randomised_seed42 | 0.870689 → 0.870689 (4e-7) | 0.883358 → 0.883354 (4e-6) | 0.983084 → 0.983084 (0) | 0.845059 → 0.845075 (2e-5) | MATCH |
| cold_rna_on_seed42 | 0.897175 → 0.897208 (3e-5) | 0.909931 → 0.909853 (8e-5) | 0.885039 → 0.885039 (0) | 0.707148 → 0.707156 (8e-6) | MATCH |
| cold_disease_on_seed42 | 0.213020 → 0.213020 (3e-8) | 0.346114 → 0.346117 (2e-6) | 0.840473 → 0.840473 (0) | 0.298982 → 0.298982 (0) | MATCH |
| cold_disease_randomised_seed43 | 0.754885 → 0.754885 (3e-8) | 0.683446 → 0.683444 (2e-6) | 0.965289 → 0.965289 (0) | 0.602866 → 0.602815 (5e-5) | MATCH |
| random_on_seed46 (worst case) | 0.880319 → 0.880288 (3e-5) | 0.892369 → 0.892264 (1.1e-4) | 0.984634 → 0.984634 (0) | 0.854840 → 0.852856 (2.0e-3) | MATCH (rounding) |

All 35 runs: max |ΔAUC| = 6.3e-5, max |ΔAUPR| = 1.09e-3 (cold_rna_on_seed46), max |ΔHits@10| = 3.9e-4, max |ΔMRR| = 1.98e-3 (random_on_seed46; next 1.41e-3 random_randomised_seed44). num_queries matched in 35/35. The two MRR values marginally above 1e-3 are consistent with the stated mechanism: predictions are saved at 6 dp, so near-identical scores collapse into ties and the 0.5·ties term shifts MRR; no run shows a material discrepancy. Aggregation in §5 uses my recomputed values (differences vs results.json values are immaterial to every cell).

## 2. Ranking metrics provenance
All of AUC, AUPR, Hits@10, Hits@50, Recall@50, MRR, num_queries were present in every results.json and were ALL independently recomputed by me from the saved predictions (see §1). Nothing was taken on trust; the summary uses recomputed values that match results.json within rounding.

## 3. Split integrity (set comparisons on persisted split JSONs, ALL runs, not log trust)
Code basis: `train_v2_ablation.py:train_graph_from` builds message passing ONLY from `rd_splits["train"]` and the bridge-selected RNA-drug train set; `evaluate.py:split_edges` is pair-disjoint by construction/assert.

- Pair disjointness, all 35 runs: rna_disease train∩val = train∩test = val∩test = 0; rna_drug train∩test = 0 (real splits). Random regime: test edges absent from training MP graph — verified, 0 overlaps in all 15 random runs (rd train = 37,754, test = 4,719 per seed).
- cold_rna (all 5 seeds, ≥2 required): 186 held-out RNA nodes per seed (nodes in val/test, absent from train). Leaked training edges touching a held-out RNA: rna_disease train = **0**, rna_drug train = **0**, every seed. Held-out RNAs also absent from the rd train node set (0).
- cold_disease (all 5 seeds × 3 bridges; splits identical across bridges per seed): 432 held-out disease nodes per seed (216 val + 216 test). Leaked rna_disease train edges touching a held-out disease: **0**, every run. (RNA-drug edges cannot leak a disease — different target type.)
- Caveat (by design, not a leak of the disease task): in randomised runs the rewired RNA-drug MP edges coincide with real held-out (val+test) RNA-drug pairs at chance level (see §4); the RNA-disease test edges themselves are never in MP.

## 4. Bridge sanity (all 35 bridge_info files + persisted files)
- ON (15 runs): drug_edges_in_message_passing > 0 in every run and equals the persisted rna_drug train file count exactly (5,786 for random/cold_disease; 4,769/4,758/4,709/4,673/4,738 for cold_rna seeds 42–46).
- OFF (10 runs): drug_edges_in_message_passing = 0 in every off run. No exceptions.
- RANDOMISED (10 runs): MP count = 5,786 = on-mode train count for the same seed in every run. I independently recomputed degree sequences from the persisted `rna_drug_train_rewired.json` vs `rna_drug_train.json` for all 10 randomised runs: max degree deviation = 0 (both RNA and drug sides), duplicate rewired edges = 0 — degrees exactly preserved, not just as logged. bridge_info degree_max_abs_deviation = 0 and duplicate_edges_remaining = 0 agree. Rewired overlap vs real full RNA-drug set 2,462–2,515 vs chance expectation 2,546–2,563; vs real held-out pairs 431–487 vs chance 448–468 — i.e. chance-level only, as intended for a degree-matched control. (Rewired files/splits for random and cold_disease are identical per seed because the RNA-drug split is random in both regimes — expected, not an error.)

## 5. Aggregate — mean ± sample std (ddof=1, across the 5 seeds), recomputed metrics
Written to `outputs/grid/grid_summary.csv` (also includes Hits@50/Recall@50 columns).

| regime | bridge | n | AUC | AUPR | Hits@10 | MRR |
|---|---|---|---|---|---|---|
| random | on | 5 | 0.8720 ± 0.0056 | 0.8855 ± 0.0047 | 0.9823 ± 0.0022 | 0.8422 ± 0.0076 |
| random | off | 5 | 0.8744 ± 0.0030 | 0.8868 ± 0.0041 | 0.9831 ± 0.0009 | 0.8456 ± 0.0064 |
| random | randomised | 5 | 0.8743 ± 0.0042 | 0.8874 ± 0.0044 | 0.9834 ± 0.0013 | 0.8457 ± 0.0084 |
| cold_rna | on | 5 | 0.8878 ± 0.0140 | 0.9002 ± 0.0121 | 0.8838 ± 0.0227 | 0.7134 ± 0.0331 |
| cold_disease | on | 5 | 0.2840 ± 0.2282 | 0.4001 ± 0.1331 | 0.8239 ± 0.0745 | 0.3404 ± 0.1194 |
| cold_disease | off | 5 | 0.2181 ± 0.0931 | 0.3540 ± 0.0329 | 0.7961 ± 0.0273 | 0.2920 ± 0.0292 |
| cold_disease | randomised | 5 | 0.3067 ± 0.2521 | 0.4107 ± 0.1526 | 0.8261 ± 0.0829 | 0.3477 ± 0.1434 |

Hits@50 / Recall@50 (identical by construction): random ≈ 1.0000 all bridges; cold_rna_on 0.9723 ± 0.0102; cold_disease on 0.9995 ± 0.0007, off 0.9995 ± 0.0004, randomised 0.9994 ± 0.0008. These near-1.0 values coexist with low global AUC in cold_disease because ranking is per-query against only that query's ~1×ratio negatives — a much easier task; do not read Hits@50 as evidence of cold-disease skill (see §6).

## 6. Cold-disease investigation (from the artefacts)
Facts: (a) Disease features are the seeded random fallback — `outputs/dataset_v2/build_stats.json`: "seeded randn (seed=42)… dataset-v2 ships no disease features", dim 128, all 2,483 disease nodes. A held-out disease therefore has a pure-noise feature vector and zero training edges: there is no learnable signal distinguishing it. (b) Test-set composition: per seed, test positives touch only the 216 test-held diseases (median 5–6 positives/disease; 3,813–5,912 positives), but the per-query test negatives are drawn from ALL diseases: only ~17% (659–1,040) are held-out diseases, ~65–70% (2,644–4,111) are TRAIN diseases, the rest have no train edge. (c) Scores: in the low-AUC seeds, mean score for positives ≈ mean score for held-out-disease negatives (e.g. on/seed44: 0.005 vs 0.004) while TRAIN-disease negatives score 0.34–0.67. The model scores warm diseases high regardless of the query, so global AUC — which pools warm negatives against cold positives — is mechanically driven far below 0.5. (d) My diagnostic AUC restricted to cold-vs-cold (positives vs held-out-disease negatives only) is 0.42–0.52 across all 15 cold_disease runs — chance. There is no cold-disease discrimination in any bridge mode. (e) Seed 43 is not a success case: there the score scale collapses (pos ≈ 0.45, warm negatives ≈ 0.45 in on/off), so the warm-negative penalty largely disappears and pooled AUC rises (on 0.690, off 0.384, randomised 0.755) while its cold-vs-cold AUC stays at chance (0.455–0.463). The randomised bridge scoring highest on seed 43 confirms the variation is training/score-scale dynamics, not bridge content.
Can be concluded: the cold_disease global AUC/AUPR numbers are an evaluation-composition artefact (cold positives vs mostly warm negatives) on top of featureless (random) held-out disease nodes; seed-to-seed spread (std 0.09–0.25) is dominated by one seed's score-scale behaviour. Cannot be concluded: anything about drug-bridge efficacy, or about cold-disease prediction skill, from this regime as constructed. A meaningful cold-disease test would need negatives restricted to held-out diseases (that diagnostic is ~0.5 here) and/or real disease features.

## 7. Plain verdict on the bridge effect
Noise floor note: differences ≲1e-4 are run-to-run noise; the differences below are larger than that but are judged against seed std.

- **random regime: ON does NOT beat OFF, and ON does NOT beat RANDOMISED.** ON is in fact marginally below both controls on all four headline metrics (AUC 0.8720 vs 0.8744 off / 0.8743 randomised; AUPR 0.8855 vs 0.8868 / 0.8874; Hits@10 0.9823 vs 0.9831 / 0.9834; MRR 0.8422 vs 0.8456 / 0.8457). Gaps (~0.002–0.003) are within seed std, so the honest statement is: no bridge benefit in the random regime — the real drug bridge performs indistinguishably from, if anything slightly worse than, both no bridge and a degree-matched random bridge.
- **cold_rna regime: the bridge effect cannot be judged from this grid** — only the ON cell exists (AUC 0.8878 ± 0.0140, AUPR 0.9002 ± 0.0121, Hits@10 0.8838, MRR 0.7134); there is no OFF or RANDOMISED cold_rna cell to compare against. Any claim of a bridge benefit in cold_rna would be unsupported by these runs.
- **cold_disease regime: ON does NOT beat RANDOMISED** (AUC 0.2840 vs 0.3067; AUPR 0.4001 vs 0.4107; MRR 0.3404 vs 0.3477; Hits@10 essentially tied 0.8239 vs 0.8261). ON's mean is above OFF (0.2181), but per §6 the regime's global metrics are a composition artefact with chance-level cold-vs-cold discrimination (~0.5) under every bridge, and the means are dominated by the seed-43 score-scale outlier — so even the ON > OFF gap in this regime cannot be credited to the bridge. No bridge benefit is demonstrated in cold_disease.

Overall: across the 35 verified runs, the drug bridge (ON) nowhere beats its degree-matched randomised control. The publishable-asset framing of a drug-bridge benefit is NOT supported by this grid as it stands.
