"""Splits, negative sampling and metrics for ASMSG v2 (also used by train.py).

Leakage rules:
 * split AFTER de-duplication (builder guarantees unique edges)
 * pair-disjoint: a (rna, target) pair appears in exactly one split
 * message passing uses ONLY train edges (train.py builds its graph from
   the train split; val/test edges are removed, incl. reverse copies)
 * negative sets for train/val/test are drawn from INDEPENDENT RNG streams
   and asserted pairwise disjoint (C1 fix)
 * in cold regimes, held-out nodes never appear in training negatives,
   training supervision or training message passing, on EITHER task (C2/C3)
 * degree-biased sampling uses TRAIN-ONLY degrees (M1 fix)
Regimes:
 random      : random pair split -- TRANSDUCTIVE (nodes seen in training)
 cold_rna    : all pairs of held-out RNAs go to val/test
 cold_disease: all pairs of held-out diseases go to val/test (rna-disease only)
Negative sampling: 'uniform' or 'degree' (degree-BIASED: targets sampled
proportional to (train degree)^0.75 -- this is NOT degree-matched),
excluding all known positives; pos:neg ratio configurable.
Ranking metrics (Hits@k, Recall@50, MRR) are PER-QUERY: each positive is
ranked against the candidate negatives of its own query RNA, then averaged
(macro) over queries (C4 fix). AUC/AUPR remain global classification metrics.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

def split_edges(pairs, regime="random", seed=42, val_frac=0.1, test_frac=0.1,
                num_rna=None, num_target=None, forced_node_split=None, forced_col=0):
    """Split pairs into train/val/test.

    forced_node_split: optional {node_id: 'val'|'test'} mapping applied to
    column `forced_col`. Used to propagate a cold split from one task to
    another (C2): e.g. RNAs held out of the RNA-disease task are forced out
    of the RNA-drug TRAIN split too, landing in the same val/test split.
    """
    pairs = sorted(set(map(tuple, pairs)))
    rng = np.random.RandomState(seed)
    idx = {"train": [], "val": [], "test": []}
    rest = []
    for p in pairs:
        if forced_node_split and p[forced_col] in forced_node_split:
            idx[forced_node_split[p[forced_col]]].append(p)
        else:
            rest.append(p)
    if regime == "random" or forced_node_split:
        order = rng.permutation(len(rest))
        n_test, n_val = int(len(rest) * test_frac), int(len(rest) * val_frac)
        test_i, val_i = set(order[:n_test].tolist()), set(order[n_test:n_test + n_val].tolist())
        for i, p in enumerate(rest):
            idx["test" if i in test_i else "val" if i in val_i else "train"].append(p)
    elif regime in ("cold_rna", "cold_disease"):
        col = 0 if regime == "cold_rna" else 1
        nodes = sorted({p[col] for p in rest})
        rng.shuffle(nodes)
        n_test, n_val = max(1, int(len(nodes) * test_frac)), max(1, int(len(nodes) * val_frac))
        test_n, val_n = set(nodes[:n_test]), set(nodes[n_test:n_test + n_val])
        for p in rest:
            idx["test" if p[col] in test_n else "val" if p[col] in val_n else "train"].append(p)
    else:
        raise ValueError(f"unknown regime {regime}")
    assert not (set(idx["train"]) & set(idx["val"]) or set(idx["train"]) & set(idx["test"])
                or set(idx["val"]) & set(idx["test"])), "split is not pair-disjoint"
    return idx

def cold_node_assignments(splits, col=0):
    """{node: 'val'|'test'} for nodes held out of train in a cold split."""
    out = {}
    for name in ("val", "test"):
        for p in splits[name]:
            out[p[col]] = name
    return out

def heldout_nodes(splits, col=0):
    """Set of nodes (column `col`) that appear only in val/test."""
    train_nodes = {p[col] for p in splits["train"]}
    return ({p[col] for p in splits["val"]} | {p[col] for p in splits["test"]}) - train_nodes

def save_splits(splits_by_task, out_dir: Path, regime, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    for task, splits in splits_by_task.items():
        for name, pairs in splits.items():
            (out_dir / f"{task}_{name}.json").write_text(json.dumps(pairs))
    (out_dir / "split_meta.json").write_text(json.dumps(
        {"regime": regime, "seed": seed,
         "counts": {t: {k: len(v) for k, v in s.items()} for t, s in splits_by_task.items()}}, indent=2))

def sample_negatives(pos_pairs, num_rna, num_target, ratio=1, strategy="uniform",
                     seed=42, all_pos=None, train_pos=None,
                     allowed_rna=None, allowed_target=None):
    """Sample negatives. Callers must use a DIFFERENT seed per split (C1).

    train_pos: positives used for degree counts -- TRAIN split only (M1).
    allowed_rna / allowed_target: optional iterables restricting which
    nodes may appear (C3: training negatives exclude held-out nodes).
    Under-delivery is reported loudly, never silent.
    """
    rng = np.random.RandomState(seed)
    forbidden = set(map(tuple, all_pos if all_pos is not None else pos_pairs))
    need = int(len(pos_pairs) * ratio)
    deg_src = train_pos if train_pos is not None else pos_pairs
    deg = np.ones(num_target, dtype=float)
    for _, t in deg_src:
        deg[t] += 1.0
    rna_pool = sorted(allowed_rna) if allowed_rna is not None else list(range(num_rna))
    tgt_pool = sorted(allowed_target) if allowed_target is not None else list(range(num_target))
    if not rna_pool or not tgt_pool:
        print(f"[sample_negatives] WARNING: empty candidate pool; returning 0 of {need}")
        return []
    tgt_deg = np.array([deg[t] for t in tgt_pool], dtype=float)
    probs = tgt_deg ** 0.75; probs /= probs.sum()
    negs = set()
    tries = 0
    while len(negs) < need and tries < need * 50 + 100:
        tries += 1
        r = rna_pool[int(rng.randint(len(rna_pool)))]
        t = tgt_pool[int(rng.choice(len(tgt_pool), p=probs))] if strategy == "degree" \
            else tgt_pool[int(rng.randint(len(tgt_pool)))]
        if (r, t) not in forbidden:
            negs.add((r, t))
    if len(negs) < need:
        print(f"[sample_negatives] WARNING: under-delivered negatives: "
              f"requested {need}, got {len(negs)} after {tries} tries")
    return sorted(negs)

def sample_query_negatives(pos_pairs, num_target, ratio=1, strategy="uniform",
                           seed=42, all_pos=None, train_pos=None):
    """Per-query negatives for val/test (C4): for each positive (r, t), sample
    `ratio` negatives (r, t') for the SAME query RNA r, so every evaluated
    query has its own candidate set. Excludes all_pos (all known positives
    plus any negatives already drawn for other splits). Under-delivery is
    reported loudly.
    """
    rng = np.random.RandomState(seed)
    forbidden = set(map(tuple, all_pos if all_pos is not None else pos_pairs))
    deg_src = train_pos if train_pos is not None else pos_pairs
    deg = np.ones(num_target, dtype=float)
    for _, t in deg_src:
        deg[t] += 1.0
    probs = deg ** 0.75; probs /= probs.sum()
    negs = set()
    for r, _ in pos_pairs:
        got, tries = 0, 0
        while got < ratio and tries < ratio * 50 + 100:
            tries += 1
            t = int(rng.choice(num_target, p=probs)) if strategy == "degree" else int(rng.randint(num_target))
            if (r, t) not in forbidden and (r, t) not in negs:
                negs.add((r, t)); got += 1
        if got < ratio:
            print(f"[sample_query_negatives] WARNING: under-delivered for query rna={r}: "
                  f"requested {ratio}, got {got}")
    return sorted(negs)

def assert_negative_sets_disjoint(neg_by_split):
    """C1 guard: train/val/test negative sets must be pairwise disjoint."""
    names = list(neg_by_split)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = set(neg_by_split[names[i]]) & set(neg_by_split[names[j]])
            assert not overlap, (f"negative sets {names[i]} and {names[j]} overlap "
                                 f"on {len(overlap)} pairs, e.g. {sorted(overlap)[:3]}")
    return True

def metrics_per_query(pos_pairs, pos_scores, neg_pairs, neg_scores):
    """Per-query ranking metrics (C4). Each query RNA's positives are ranked
    against that same RNA's candidate negatives only; metrics are averaged
    (macro) over queries that have at least one positive and one negative.
    Returns {} for ranking keys if no query qualifies.
    """
    neg_by_q = defaultdict(list)
    for (r, _), s in zip(neg_pairs, neg_scores):
        neg_by_q[r].append(float(s))
    pos_by_q = defaultdict(list)
    for (r, _), s in zip(pos_pairs, pos_scores):
        pos_by_q[r].append(float(s))
    hits10, hits50, mrrs = [], [], []
    for q, pss in pos_by_q.items():
        nss = neg_by_q.get(q, [])
        if not nss:
            continue
        ranks = []
        for ps in pss:
            # rank among this query's candidates: negatives strictly above,
            # plus half the ties (deterministic tie handling)
            greater = sum(1 for s in nss if s > ps)
            ties = sum(1 for s in nss if s == ps)
            ranks.append(greater + 0.5 * ties + 1.0)
        hits10.append(float(np.mean([rk <= 10 for rk in ranks])))
        hits50.append(float(np.mean([rk <= 50 for rk in ranks])))
        mrrs.append(float(np.mean([1.0 / rk for rk in ranks])))
    if not mrrs:
        return {"Hits@10": float("nan"), "Hits@50": float("nan"),
                "Recall@50": float("nan"), "MRR": float("nan"), "num_queries": 0}
    return {"Hits@10": float(np.mean(hits10)), "Hits@50": float(np.mean(hits50)),
            "Recall@50": float(np.mean(hits50)), "MRR": float(np.mean(mrrs)),
            "num_queries": len(mrrs)}

def metrics_from_scores(pos_scores, neg_scores, pos_pairs=None, neg_pairs=None):
    y = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
    s = np.array(list(pos_scores) + list(neg_scores), dtype=float)
    out = {}
    out["AUC"] = float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")
    out["AUPR"] = float(average_precision_score(y, s)) if len(set(y)) == 2 else float("nan")
    if pos_pairs is not None and neg_pairs is not None:
        out.update(metrics_per_query(pos_pairs, pos_scores, neg_pairs, neg_scores))
    else:
        raise ValueError("ranking metrics require pos_pairs/neg_pairs for per-query computation")
    return out

@torch.no_grad()
def evaluate(model, data, pos_pairs, neg_pairs, target_type):
    model.eval()
    h = model(data.x_dict, data.edge_index_dict)
    def score(pairs):
        if not pairs: return []
        r = torch.tensor([p[0] for p in pairs]); t = torch.tensor([p[1] for p in pairs])
        return model.predict_link(h["rna"][r], h[target_type][t]).sigmoid().cpu().tolist()
    return metrics_from_scores(score(pos_pairs), score(neg_pairs),
                               pos_pairs=pos_pairs, neg_pairs=neg_pairs)

if __name__ == "__main__":
    # tiny self-check of split disjointness
    p = [(i, j) for i in range(20) for j in range(5)]
    for reg in ("random", "cold_rna", "cold_disease"):
        s = split_edges(p, reg)
        print(reg, {k: len(v) for k, v in s.items()})
    print("evaluate.py self-check OK")
