# Independent Verification — DiseaseBERT (PubMedBERT disease features) 25 runs

Verifier: independent, read-only over run outputs. Metrics recomputed with the
pipeline's own definitions (`src/evaluate.py::metrics_from_scores` /
`metrics_per_query`: global AUC/AUPR; per-query Hits@10/MRR with
greater + 0.5·ties ranking). Graph checked: disease_dim 768,
RD pairs 47,192, RG pairs 7,232. All 25 manifest runs present and
`completed` in run_progress.csv (run_failures.log empty). Note:
`both_cold_meta.json` lives inside `splits/seed<N>/`, not the run root.

## Check 1 — Metric recomputation: PASS (all 25 runs, not just 8)
Spread: all 3 regimes × all 3 bridge conditions × all 5 seeds.
Max |recomputed − results.json| over 25 runs:
AUC 1.37e-05, AUPR 2.14e-05, Hits@10 0.0, MRR 1.01e-03
(the MRR max is random/seed42 — exactly the known 6-decimal score-rounding
effect; everything else ≤2e-05). Prediction positives exactly equal the
persisted test split in every run; no duplicate prediction pairs.

## Check 2 — Split integrity: PASS (all 25)
- random: train/val/test pair-disjoint both relations; test∩train = val∩train = 0;
  split union = full graph sets (RD 47,192 / RG 7,232) every seed.
- cold_disease: 432 held-out diseases per seed; **0** RD train edges touching a
  held disease (diseases have no RG edges, so RD is the only applicable
  relation); all test positives involve held diseases (216 test diseases/seed);
  RD counts e.g. seed42 38,862/4,309/4,021, union 47,192 every seed.
- both_cold (bc_meta held sets ONLY): 0 RD train edges touching held RNAs or
  held diseases; 0 RG train edges touching held RNAs; every test pair is
  (held-RNA-test × held-disease-test), val likewise; coverage reconciles
  exactly every seed: RD train+val+test+excluded_mixed = 47,192
  (excluded 14,714–16,791/seed), RG train+val+test = 7,232; meta counts match
  the split files; n_held_rna 186, n_held_disease 432 per seed.

## Check 3 — Bridge conditions: PASS (all 25)
- ON: drug_edges_in_message_passing = rg_train_real (5,786 cold_disease/random;
  4,673–4,769 both_cold), matching the persisted RG train files.
- OFF: exactly 0 in all 5 runs.
- RANDOMISED: persisted `rna_drug_train_rewired.json` checked directly —
  5,786 edges, 0 duplicates, RNA degree sequence AND drug degree sequence
  exactly equal to the real RG train set in all 5 seeds (bridge_info
  max/mean degree deviation 0/0.0 corroborated). Overlap vs real full set
  2,462–2,515 vs chance expectation ~2,546–2,563 (chance-level only).

## Check 4 — Aggregation (recomputed values, mean ± std ddof=1, 5 seeds)
See verifier_summary.csv.

| regime | bridge | AUC | AUPR | Hits@10 | MRR |
|---|---|---|---|---|---|
| cold_disease | on | 0.4344 ± 0.2312 | 0.4668 ± 0.1655 | 0.8681 ± 0.0715 | 0.4258 ± 0.1720 |
| cold_disease | off | 0.5021 ± 0.2058 | 0.5118 ± 0.1414 | 0.8939 ± 0.0713 | 0.4702 ± 0.1196 |
| cold_disease | randomised | 0.4442 ± 0.2318 | 0.4720 ± 0.1756 | 0.8696 ± 0.0771 | 0.4300 ± 0.1851 |
| both_cold | on | 0.5470 ± 0.2346 | 0.5329 ± 0.1574 | 0.9080 ± 0.0837 | 0.4835 ± 0.1323 |
| random | on | 0.8603 ± 0.0054 | 0.8754 ± 0.0046 | 0.9797 ± 0.0020 | 0.8313 ± 0.0113 |

## Check 5 — Cold-vs-cold diagnostic (cold_disease; pooled AUC of test
positives vs only those test negatives whose candidate disease is in the
TEST-held disease slice; union-of-held variant within ±0.01 of these)
| bridge | per-seed AUC | mean ± std |
|---|---|---|
| on | 0.6373, 0.7918, 0.6921, 0.6606, 0.7634 | **0.7090 ± 0.0663** |
| off | 0.6583, 0.4229, 0.7129, 0.3580, 0.7703 | 0.5845 ± 0.1829 |
| randomised | 0.6329, 0.7885, 0.6965, 0.6633, 0.7030 | **0.6968 ± 0.0584** |
Negatives kept: 331–515 of 3,813–5,912 per run. (Cold-vs-cold AUPR ~0.96 is
prevalence-inflated — ~92% positives after filtering — and is not evidence;
AUC is the measure.) Previous randn-feature verifier: ~0.42–0.52 (chance).

## Check 6 — vs randn-feature baselines (reference values as supplied)
- cold_disease ON pooled AUC 0.4344 ± 0.2312 vs 0.2840 ± 0.2282 (up, still < 0.5, huge variance)
- cold_disease OFF 0.5021 vs 0.2181; RAND 0.4442 vs 0.3067
- both_cold ON 0.5470 ± 0.2346 vs 0.2344 ± 0.1293 (up, still near chance, per-seed 0.25–0.81)
- random ON 0.8603 ± 0.0054 vs 0.8720 ± 0.0056; AUPR 0.8754 vs 0.8855 (−0.012 / −0.010)

## Verdicts
(i) **Partially yes — on the artefact-free measure, no on the pooled headline.**
Cold-vs-cold AUC rose from chance (~0.42–0.52 with randn features) to
0.7090 ± 0.0663 (ON), above 0.63 in every seed: the model now genuinely
discriminates among unseen diseases using PubMedBERT features. But pooled
cold_disease AUC is still below chance (0.4344), i.e. scores for held-out
diseases remain systematically miscalibrated against warm-disease negatives —
the pooled artefact was not fixed.
(ii) **No.** ON vs randomised: pooled 0.4344 vs 0.4442 (Δ −0.010);
cold-vs-cold 0.7090 vs 0.6968 (Δ +0.012, paired per-seed diffs mostly ≤0.005).
The drug bridge does not beat its degree-matched randomised control under
the fixed features.
(iii) **Yes.** Warm random regime survived the swap: AUC 0.8603 ± 0.0054
(baseline 0.8720 ± 0.0056), AUPR 0.8754 (baseline 0.8855), tight seed spread —
sanity intact, at a small ~0.01 cost.
