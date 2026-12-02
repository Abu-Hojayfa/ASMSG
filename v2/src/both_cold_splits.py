"""Both-cold splits for ASMSG v2 (NEW file; evaluate.py / train.py untouched).

Regime `both_cold`: a set of RNAs AND a set of diseases are held out
SIMULTANEOUSLY. This is strictly harder than cold_rna / cold_disease: a test
positive's RNA *and* disease are both unseen in training.

Holdout fractions (rationale)
------------------------------
Mirrors the existing cold regimes in evaluate.split_edges exactly: for the
cold axis, nodes are the sorted unique nodes *appearing in the RNA-disease
pairs* (NOT all graph nodes -- an RNA/disease with no RNA-disease edge can
never produce a test positive, exactly as in cold_rna/cold_disease), shuffled
with np.random.RandomState(seed); n_test = max(1, int(n_nodes * test_frac))
nodes go to test, then n_val = max(1, int(n_nodes * val_frac)) to val.
Configs use val_frac = test_frac = 0.1 (same as every existing config), so
both_cold holds out 10% of RD-bearing RNAs for test + 10% for val, and
independently 10% + 10% of RD-bearing diseases. The SAME RandomState(seed)
stream is used, RNA axis first, then disease axis (deterministic per seed).
Expected test-positive share is ~test_frac**2 = ~1% of RNA-disease pairs.

Split definitions (RNA-disease, pairs (rna, disease))
-----------------------------------------------------
  test : rna in test_rnas     AND disease in test_diseases
  val  : rna in val_rnas      AND disease in val_diseases
  train: rna in NO held-out set AND disease in NO held-out set
  EXCLUDED from every split (counted as `excluded_mixed`): any pair that is
  not train/test/val under the rules above -- i.e. pairs touching exactly
  one held-out axis, or crossing the val/test slices (val RNA x test
  disease, test RNA x val disease). This exclusion is the defining cost of
  both-cold: those pairs are neither supervision nor evaluation.

Validation convention: val is carved the SAME way as test, from a SEPARATE
holdout slice (val_rnas x val_diseases, disjoint from the test slices on
both axes). This mirrors cold_disease/cold_rna, where val and test are
disjoint node slices of the same cold axis (nodes[:n_test] = test,
nodes[n_test:n_test+n_val] = val in split_edges).

Split definitions (RNA-drug, pairs (rna, drug))
-----------------------------------------------
Diseases have NO drug edges: the RNA-drug relation is (rna, drug), so the
disease holdout cannot touch it directly -- stated explicitly. The RNA
holdout DOES propagate, mirroring the C2 fix for cold_rna
(cold_node_assignments + forced_node_split in train.py):
  val  : rna in val_rnas
  test : rna in test_rnas
  train: rna in NO held-out set
Consequently the train graph (message passing) excludes EVERY edge touching
a held-out RNA or a held-out disease, for BOTH relations: RNA-disease train
edges touch neither by construction above; RNA-drug train edges touch no
held-out RNA, and no RNA-drug edge of any split touches a disease at all.
Note (mirrors cold_rna): the RNA holdout universe is the RD-bearing RNAs,
so an RNA that appears only in RNA-drug pairs is never held out and its
drug edges stay in train -- same behaviour as the existing C2 propagation.

Negative sampling
-----------------
Follows the pipeline's existing convention (train.py): training negatives
come from evaluate.sample_negatives with allowed_rna / allowed_target
restricted to nodes in NO held-out set (the C3 fix, generalised here to
BOTH axes at once -- in train.py the cold_rna and cold_disease branches
each populate only one of the two held sets; both_cold populates both), so
no held-out-node pair can be sampled into train negatives. Val/test
negatives are per-query via evaluate.sample_query_negatives, exactly as in
train.py (C1/C4: independent derived seeds seed*1000+{101,202,303}, each
split's negatives added to the next split's forbidden set, disjointness
asserted). Use sample_negatives_both_cold() below to get exactly that.

Integration (see also the audit script src/audit_both_cold_splits.py)
--------------------------------------------------------------------
train.py and train_v2_ablation.py share the same run_one_seed split block.
In either file, replace the rd/rg split block with:

    if regime == "both_cold":
        rd_splits, rg_splits, bc_meta = split_both_cold(
            rd_all, rg_all, seed, cfg["val_frac"], cfg["test_frac"])
    elif regime == "cold_rna":
        ... (existing code unchanged)

and replace the held-node lines with:

    if regime == "both_cold":
        held_rna = set(bc_meta["held_rna_test"]) | set(bc_meta["held_rna_val"])
        held_dis = set(bc_meta["held_disease_test"]) | set(bc_meta["held_disease_val"])
    else:
        ... (existing code unchanged)

Use the META held sets, not sets derived from rd_splits: a held-out node
whose pairs were all excluded-mixed on the other axis appears in no
val/test pair, so cold_node_assignments(rd_splits, ...) would miss it and
its pairs could leak into train negatives. (both_cold_held_nodes() below
is splits-derived and is kept only for audit cross-checks.)

save_splits(...) works unchanged (same file names / split_meta.json
format); bc_meta can additionally be persisted as both_cold_meta.json
(save_both_cold_splits() below does both).
"""
import json
from pathlib import Path
import numpy as np

# evaluate.py is a sibling module (train.py puts src/ on sys.path the same way)
from evaluate import (split_edges, save_splits, sample_negatives,  # noqa: E402
                      sample_query_negatives, assert_negative_sets_disjoint)


def _cold_node_slices(nodes, rng, val_frac, test_frac):
    """Mirror split_edges' cold branch: shuffle, test slice first, then val."""
    nodes = sorted(set(nodes))
    rng.shuffle(nodes)
    n_test = max(1, int(len(nodes) * test_frac))
    n_val = max(1, int(len(nodes) * val_frac))
    return {"test": set(nodes[:n_test]),
            "val": set(nodes[n_test:n_test + n_val])}


def both_cold_assignments(rd_pairs, seed=42, val_frac=0.1, test_frac=0.1):
    """{axis: {node: 'val'|'test'}} holdout assignments from RNA-disease pairs.

    Axis universes are the nodes appearing in rd_pairs (col 0 = RNA,
    col 1 = disease), exactly as split_edges derives cold nodes.
    """
    rng = np.random.RandomState(seed)
    slices = {"rna": _cold_node_slices([p[0] for p in rd_pairs], rng, val_frac, test_frac),
              "disease": _cold_node_slices([p[1] for p in rd_pairs], rng, val_frac, test_frac)}
    return {axis: {n: name for name in ("val", "test") for n in slices[axis][name]}
            for axis in slices}, slices


def split_both_cold(rd_pairs, rg_pairs, seed=42, val_frac=0.1, test_frac=0.1):
    """Build both-cold splits for both relations.

    Returns (rd_splits, rg_splits, meta) where each splits dict is
    {'train': [...], 'val': [...], 'test': [...]} of sorted unique pairs
    (same shape as evaluate.split_edges' return), and meta records the
    held-out node sets and the excluded-mixed counts.
    """
    rd_pairs = sorted(set(map(tuple, rd_pairs)))
    rg_pairs = sorted(set(map(tuple, rg_pairs)))
    assignments, slices = both_cold_assignments(rd_pairs, seed, val_frac, test_frac)
    test_r, val_r = slices["rna"]["test"], slices["rna"]["val"]
    test_d, val_d = slices["disease"]["test"], slices["disease"]["val"]
    held_r, held_d = test_r | val_r, test_d | val_d

    rd = {"train": [], "val": [], "test": []}
    excluded_rd = 0
    for r, d in rd_pairs:
        if r in test_r and d in test_d:
            rd["test"].append((r, d))
        elif r in val_r and d in val_d:
            rd["val"].append((r, d))
        elif r not in held_r and d not in held_d:
            rd["train"].append((r, d))
        else:
            excluded_rd += 1  # one axis held out, or val/test cross-slice

    # RNA-drug: propagate the RNA holdout exactly as the C2 fix does for
    # cold_rna (forced_node_split on col 0). Diseases have no drug edges.
    rg = split_edges(rg_pairs, "random", seed, val_frac, test_frac,
                     forced_node_split=assignments["rna"], forced_col=0)

    # Pair-disjointness across all splits, both relations (split_edges
    # asserts its own; assert the hand-built RD splits here too).
    for splits in (rd, rg):
        assert not (set(splits["train"]) & set(splits["val"])
                    or set(splits["train"]) & set(splits["test"])
                    or set(splits["val"]) & set(splits["test"])), "split is not pair-disjoint"
    meta = {"regime": "both_cold", "seed": seed,
            "val_frac": val_frac, "test_frac": test_frac,
            "held_rna_test": sorted(test_r), "held_rna_val": sorted(val_r),
            "held_disease_test": sorted(test_d), "held_disease_val": sorted(val_d),
            "n_held_rna": len(held_r), "n_held_disease": len(held_d),
            "rna_universe": len({p[0] for p in rd_pairs}),
            "disease_universe": len({p[1] for p in rd_pairs}),
            "excluded_mixed_rna_disease": excluded_rd,
            "counts": {"rna_disease": {k: len(v) for k, v in rd.items()},
                       "rna_drug": {k: len(v) for k, v in rg.items()}}}
    return rd, rg, meta


def both_cold_held_nodes(rd_splits):
    """(held_rna, held_dis) = nodes in val/test but never train, both axes.

    Drop-in replacement for train.py's per-regime held_rna/held_dis lines
    (C3): under both_cold BOTH sets are non-empty.
    """
    held_rna = ({p[0] for p in rd_splits["val"]} | {p[0] for p in rd_splits["test"]})
    held_dis = ({p[1] for p in rd_splits["val"]} | {p[1] for p in rd_splits["test"]})
    return held_rna, held_dis


def sample_both_cold_negatives_with_held(rd_splits, rd_all, n_rna, n_dis, seed,
                                         held_rna, held_dis,
                                         neg_ratio=1, neg_strategy="uniform"):
    """Train/val/test negatives for the RNA-disease task, train.py convention.

    Train negatives exclude EVERY held-out node on both axes (allowed pools
    = all graph nodes minus held_rna / held_dis). Val/test negatives are
    per-query (C4). Independent derived seeds and disjointness asserted
    (C1). Returns {'train': [...], 'val': [...], 'test': [...]}.

    Held sets are passed explicitly (not derived from the splits) for a
    reason: a held-out node whose pairs were all excluded-mixed on the
    other axis may appear in NO val/test pair, so held sets derived from
    the splits alone (both_cold_held_nodes) can understate the true
    holdout. The meta dict from split_both_cold carries the authoritative
    sets (held_rna_test/val, held_disease_test/val).
    """
    train_kw = dict(train_pos=rd_splits["train"],
                    allowed_rna=[r for r in range(n_rna) if r not in held_rna],
                    allowed_target=[d for d in range(n_dis) if d not in held_dis])
    split_offsets = {"train": 101, "val": 202, "test": 303}  # train.py's C1 offsets
    neg, already = {}, list(rd_all)
    for k in ("train", "val", "test"):
        if k == "train":
            neg[k] = sample_negatives(rd_splits[k], n_rna, n_dis, neg_ratio,
                                      neg_strategy, seed * 1000 + split_offsets[k],
                                      all_pos=already, **train_kw)
        else:
            neg[k] = sample_query_negatives(rd_splits[k], n_dis, neg_ratio,
                                            neg_strategy, seed * 1000 + split_offsets[k],
                                            all_pos=already, train_pos=rd_splits["train"])
        already = already + neg[k]
    assert_negative_sets_disjoint(neg)
    return neg


# The public name points at the explicit-held-set implementation; the splits-
# only convenience wrapper derives held sets from meta when available.
def sample_negatives_both_cold(rd_splits, rd_all, n_rna, n_dis, seed, meta,
                               neg_ratio=1, neg_strategy="uniform"):
    held_rna = set(meta["held_rna_test"]) | set(meta["held_rna_val"])
    held_dis = set(meta["held_disease_test"]) | set(meta["held_disease_val"])
    return sample_both_cold_negatives_with_held(
        rd_splits, rd_all, n_rna, n_dis, seed, held_rna, held_dis,
        neg_ratio=neg_ratio, neg_strategy=neg_strategy)


def save_both_cold_splits(rd_splits, rg_splits, meta, out_dir):
    """Persist splits exactly like train.py (save_splits: {task}_{split}.json
    + split_meta.json in the existing format), PLUS both_cold_meta.json with
    the held-out node sets / excluded-mixed count (new file, no format
    change to split_meta.json)."""
    out_dir = Path(out_dir)
    save_splits({"rna_disease": rd_splits, "rna_drug": rg_splits},
                out_dir, "both_cold", meta["seed"])
    (out_dir / "both_cold_meta.json").write_text(json.dumps(meta, indent=2))
    return out_dir
