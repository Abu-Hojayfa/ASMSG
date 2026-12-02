# Cold-RNA ablation fill-in — INDEPENDENT VERIFICATION

Verifier: independent subagent (did not run training). All metrics recomputed
from saved `test_predictions_seed<N>.csv` using the pipeline's own
`src/evaluate.py::metrics_from_scores` (global sklearn AUC/AUPR; per-query
Hits@10/MRR with rank = #negatives strictly above + 0.5·ties + 1, macro-averaged
over queries). Runs verified: cold_rna off + randomised, seeds 42–46 (10 runs).
Each run: 93 queries; pos/neg counts matched per seed across all 3 conditions.

## Check 1 — Metric recomputation: PASS (with rounding caveat)

Max |recomputed − results.json| over all 10 runs:
- AUC: 0.000496 (randomised seed43)
- AUPR: 0.003064 (randomised seed43)
- Hits@10: 0.001960 (randomised seed43)
- MRR: 0.001852 (randomised seed43)

All other runs ≤0.0013 per metric. Caveat: these exceed a naive 5e-7 rounding
epsilon. Explanation, verified: predictions are saved rounded to 6 decimals
(`f"{s:.6f}"` in save_test_predictions) and scores are heavily concentrated
near 0 — e.g. randomised seed43 has only 1,447 unique rounded scores for
7,198 rows (6,170 rows share a rounded score with another row). Rounding
therefore creates many artificial ties, which shifts average-precision and
the 0.5·tie rank correction vs the full-precision in-memory computation in
results.json. The discrepancies (≤0.0031) are an order of magnitude below
seed-to-seed std (0.011–0.033) and do not change any condition comparison.

## Check 2 — Bridge conditions: PASS

- OFF (all 5 seeds): bridge_info `drug_edges_in_message_passing = 0`;
  real RNA-drug train edges 4,673–4,769 per seed (saved split file, unused).
- RANDOMISED (all 5 seeds): bridge_info reports degree_max_abs_deviation=0,
  duplicate_edges_remaining=0. INDEPENDENT recount from
  `splits/seed<N>/rna_drug_train_rewired.json` vs the real
  `rna_drug_train.json`: max abs deviation of BOTH RNA and drug degree
  sequences = 0 for every seed; duplicate rewired pairs = 0 for every seed;
  rewired edge count = real train count (4,769/4,758/4,709/4,673/4,738).

## Check 3 — Split integrity (cold_rna): PASS

For all 10 new runs (186 cold RNAs per seed):
- Held-out (val/test) RNAs contribute 0 RNA-disease train edges and
  0 RNA-drug train edges.
- RNA-disease train/val/test pair sets are pairwise disjoint.
- Splits match the ON runs exactly, seed by seed: RNA-disease AND RNA-drug
  train/val/test sets are identical to `cold_rna_on_seed<N>/splits/`, and the
  held-out RNA sets are identical. The ON/OFF/RANDOMISED comparison is valid.

## Check 4 — Completed cold_rna table (mean ± sample std, n=5)

ON from grid_summary.csv (previously verifier-recomputed); OFF and
RANDOMISED from this verification's recomputed values.

| Condition | AUC | AUPR | Hits@10 | MRR |
|---|---|---|---|---|
| on | 0.887810 ± 0.013950 | 0.900182 ± 0.012131 | 0.883797 ± 0.022654 | 0.713413 ± 0.033120 |
| off | 0.888727 ± 0.013071 | 0.900816 ± 0.011438 | 0.883107 ± 0.022916 | 0.715292 ± 0.033350 |
| randomised | 0.888287 ± 0.012492 | 0.900342 ± 0.010684 | 0.882184 ± 0.020833 | 0.713226 ± 0.033168 |

Per-seed recomputed (off): AUC 0.896852/0.899684/0.881088/0.869341/0.896670;
AUPR 0.909630/0.908526/0.893620/0.884091/0.908211;
Hits@10 0.883843/0.896635/0.872549/0.851265/0.911245;
MRR 0.710782/0.738612/0.685765/0.682210/0.759092.
Per-seed recomputed (randomised): AUC 0.896550/0.899695/0.884137/0.868525/0.892531;
AUPR 0.909725/0.906874/0.895532/0.883810/0.905769;
Hits@10 0.884253/0.892789/0.871994/0.853442/0.908441;
MRR 0.708197/0.734982/0.685155/0.679852/0.757947.

## Check 5 — Plain-words verdict

There is NO bridge effect for cold_rna. ON does not beat RANDOMISED, and
ON does not beat OFF.

- ON − OFF: AUC −0.0009, AUPR −0.0006, Hits@10 +0.0007, MRR −0.0019.
- ON − RANDOMISED: AUC −0.0005, AUPR −0.0002, Hits@10 +0.0016, MRR +0.0002.

Every difference is ≤0.002 in absolute terms — roughly 0.01–0.14 of one
seed-to-seed standard deviation, i.e. indistinguishable from seed noise.
Having real drug edges, no drug edges, or degree-matched fake drug edges
makes no measurable difference when the test RNAs are cold.
