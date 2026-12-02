"""Train ASMSG v2 for RNA-disease link prediction (primary task).

ABLATION VARIANT of src/train.py (train.py itself is untouched). The ONLY
behavioural additions are: (1) a config key `drug_bridge: on|off|randomised`
controlling how RNA-drug edges enter message passing, (2) test predictions
persisted per seed as test_predictions_seed<N>.csv, (3) config keys
`output_dir` / `graph` so grid runs can write to their own folder, and
(4) extra logging / bridge_info_seed<N>.json for audit. See the unified
diff outputs/grid_prep/train_v2_ablation.diff for the exact changes.

Usage:
  python src/train_v2_ablation.py --config configs/grid/random_on_seed42.yaml
  python src/train.py --config configs/default.yaml
  python src/train.py --synthetic --epochs 3 --seeds 42   # smoke test

Message passing uses ONLY train-split edges (both edge types, so the graph
structure the encoder sees contains no val/test RNA-disease pairs; RNA-drug
edges are split the same way and also restricted to train).
Early stopping on val AUPR; best checkpoint -> outputs/best_model_seed<N>.pt
Per-seed test metrics + mean±std -> outputs/results.json

PHASE2 (this file, train_phase2.py): copy of train_v2_ablation.py with
minimal, clearly-marked changes (search for `# PHASE2:`):
  (a) the model is imported from src/models/asmsg_model_v3.py (ASMSGv2
      with an `in_dims` parameter) and in_dims is wired from config keys
      rna_dim / drug_dim / disease_dim (defaults 640 / 384 / 128 = the FM
      dims). This is what makes the similarity graph runnable
      (rna_dim=2483, drug_dim=384, disease_dim=1094).
  (b) regime `both_cold` added, exactly per the integration snippet in
      src/both_cold_splits.py's module docstring: splits come from
      split_both_cold(...), splits + both_cold_meta.json are persisted via
      save_both_cold_splits(...), held-out node sets come ONLY from the
      bc_meta dict (both_cold_held_nodes() is splits-derived, can
      understate the true holdout, and is never called in this training
      path), and negatives come from sample_negatives_both_cold(...)
      with that meta, so train negatives never sample held-out nodes.
  (c) wording fix (D1): under both_cold the RNA-drug val/test splits are
      NOT purely cold -- only their RNA endpoint is held out (drugs are
      never held out, and diseases have no drug edges at all). No text in
      this file describes RNA-drug val/test as cold.
  (d) similarity support: --graph / config `graph` may point at a
      similarity graph built by src/graph/build_graph_similarity_v2.py
      (RNA 2483-d GIP, drug 384-d ChemBERTa unchanged, disease 1094-d
      GIP); the config must then set rna_dim/drug_dim/disease_dim to
      2483/384/1094. main() validates all three dims against the graph.

Usage (phase2):
  python src/train_phase2.py --config configs/phase2/both_cold_on_seed42.yaml
  python src/train_phase2.py --config configs/phase2/similarity_random_on_seed42.yaml
"""
import argparse, copy, csv, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "graph"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from evaluate import (split_edges, save_splits, sample_negatives, evaluate,  # noqa: E402
                      sample_query_negatives, cold_node_assignments, assert_negative_sets_disjoint)
# PHASE2: model v3 = v2 + configurable in_dims (defaults identical to v2).
from asmsg_model_v3 import ASMSGv2  # noqa: E402
# PHASE2: both_cold regime (splits / persistence / negatives) -- see the
# module docstring of src/both_cold_splits.py for the integration contract.
from both_cold_splits import (split_both_cold, save_both_cold_splits,  # noqa: E402
                              sample_negatives_both_cold)

def set_seed(s):
    torch.manual_seed(s); np.random.seed(s)

def train_graph_from(data, rd_train, rg_train):
    d = copy.copy(data)
    def ei(pairs, flip=False):
        pp = [(b, a) for a, b in pairs] if flip else pairs
        return torch.tensor(list(zip(*pp)), dtype=torch.long) if pp else torch.empty((2, 0), dtype=torch.long)
    d["rna", "associates_with", "disease"].edge_index = ei(rd_train)
    d["rna", "interacts_with", "drug"].edge_index = ei(rg_train)
    d["disease", "rev_associates_with", "rna"].edge_index = ei(rd_train, True)
    d["drug", "rev_interacts_with", "rna"].edge_index = ei(rg_train, True)
    return d

# --- NEW (ablation): degree-preserving rewiring of RNA-drug train edges ---
def rewire_degree_preserving(pairs, seed, max_attempts=200):
    """Configuration-model rewiring of bipartite (rna, drug) pairs.

    Stub matching: each pair contributes one RNA stub and one drug stub;
    drug stubs are randomly permuted (RNG seeded per run seed, on a stream
    distinct from the split/negative streams) and re-paired with the RNA
    stubs, so BOTH degree sequences are preserved exactly by construction.
    Duplicate pairs created by a permutation are removed by degree-preserving
    2-edge swaps (swap the drug endpoints of two edges); if swaps stall, the
    whole permutation is resampled (up to max_attempts). The graph is
    bipartite, so a pair can never be a self-pair; duplicates are the only
    degeneracy. Returns (edges, stats) where stats reports the achieved
    degree deviation (max/mean abs difference vs the real degree sequences,
    over all nodes appearing in either edge set) -- 0.0 when exact.
    """
    rng = np.random.RandomState(seed * 100003 + 9176)
    pairs = sorted(set(map(tuple, pairs)))
    rna_stubs = [a for a, _ in pairs]
    drug_stubs = [b for _, b in pairs]
    target_rna, target_drug = Counter(rna_stubs), Counter(drug_stubs)
    cand, attempts = None, 0
    for attempts in range(1, max_attempts + 1):
        perm = rng.permutation(len(pairs))
        cand = [(rna_stubs[i], int(drug_stubs[perm[i]])) for i in range(len(pairs))]
        # degree-preserving swap fix-ups for duplicate pairs
        for _ in range(10000):
            seen, dup = {}, None
            for i, e in enumerate(cand):
                if e in seen:
                    dup = i; break
                seen[e] = i
            if dup is None:
                break
            j = int(rng.randint(len(cand)))
            if j == dup:
                continue
            (a1, d1), (a2, d2) = cand[dup], cand[j]
            new1, new2 = (a1, d2), (a2, d1)
            rest = set(cand) - {cand[dup], cand[j]}
            if new1 == new2 or new1 in rest or new2 in rest:
                continue
            cand[dup], cand[j] = new1, new2
        if len(set(cand)) == len(cand):
            break
    edges = sorted(set(cand))
    got_rna, got_drug = Counter(a for a, _ in edges), Counter(b for _, b in edges)
    devs = ([abs(got_rna[n] - target_rna[n]) for n in set(target_rna) | set(got_rna)]
            + [abs(got_drug[n] - target_drug[n]) for n in set(target_drug) | set(got_drug)])
    stats = {"rewire_attempts": attempts, "rewired_edges": len(edges),
             "duplicate_edges_remaining": len(cand) - len(edges),
             "degree_max_abs_deviation": int(max(devs)) if devs else 0,
             "degree_mean_abs_deviation": float(np.mean(devs)) if devs else 0.0}
    return edges, stats

# --- NEW (ablation): persist test predictions (train.py saved none) ---
@torch.no_grad()
def save_test_predictions(model, g, pos_pairs, neg_pairs, seed, out_path):
    """Write test_predictions_seed<N>.csv: rna,disease,score,label,split,seed
    for every test positive (label 1) and test negative (label 0). Scores are
    computed exactly as evaluate() computes them (sigmoid of predict_link)."""
    model.eval()
    h = model(g.x_dict, g.edge_index_dict)
    def score(pairs):
        if not pairs: return []
        r = torch.tensor([p[0] for p in pairs]); t = torch.tensor([p[1] for p in pairs])
        return model.predict_link(h["rna"][r], h["disease"][t]).sigmoid().cpu().tolist()
    rows = ([(r, d, s, 1) for (r, d), s in zip(pos_pairs, score(pos_pairs))]
            + [(r, d, s, 0) for (r, d), s in zip(neg_pairs, score(neg_pairs))])
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["rna", "disease", "score", "label", "split", "seed"])
        for r, d, s, y in rows:
            w.writerow([r, d, f"{s:.6f}", y, "test", seed])
    print(f"seed={seed} test predictions -> {out_path} ({len(rows)} rows: "
          f"{len(pos_pairs)} pos / {len(neg_pairs)} neg)")
    return out_path

def run_one_seed(cfg, data, rd_all, rg_all, seed, out_dir):
    set_seed(seed)
    regime = cfg["regime"]
    # PHASE2: both_cold branch, exactly per the integration snippet in
    # src/both_cold_splits.py's module docstring. bc_meta carries the
    # AUTHORITATIVE held-out node sets and is the only source of held sets
    # in this branch (both_cold_held_nodes() is splits-derived, can
    # understate the holdout, and is never called in the training path).
    bc_meta = None
    if regime == "both_cold":
        rd_splits, rg_splits, bc_meta = split_both_cold(
            rd_all, rg_all, seed, cfg["val_frac"], cfg["test_frac"])
    else:
        rd_splits = split_edges(rd_all, regime, seed, cfg["val_frac"], cfg["test_frac"])
    # C2 fix: propagate the cold split to the RNA-drug task. In cold_rna,
    # held-out RNAs are forced into the same val/test split for RNA-drug and
    # can never appear in RNA-drug TRAIN edges (message passing or otherwise).
    # PHASE2 / D1 wording: under both_cold the RNA-drug splits are built
    # inside split_both_cold (the RNA holdout is propagated the same way),
    # and the RNA-drug val/test splits are NOT purely cold -- only the RNA
    # endpoint is held out; drugs are never held out, and diseases have no
    # drug edges, so no RNA-drug split is cold on the drug side.
    if regime == "both_cold":
        pass  # PHASE2: rg_splits already built by split_both_cold above.
    elif regime == "cold_rna":
        forced = cold_node_assignments(rd_splits, col=0)
        rg_splits = split_edges(rg_all, "random", seed, cfg["val_frac"], cfg["test_frac"],
                                forced_node_split=forced, forced_col=0)
    else:
        rg_splits = split_edges(rg_all, "random", seed, cfg["val_frac"], cfg["test_frac"])
    # M2 fix: persist splits for EVERY seed, in a per-seed subdirectory.
    # PHASE2: under both_cold, save_both_cold_splits writes the same split
    # files PLUS both_cold_meta.json (the authoritative held sets).
    if regime == "both_cold":
        save_both_cold_splits(rd_splits, rg_splits, bc_meta,
                              out_dir / "splits" / f"seed{seed}")
    else:
        save_splits({"rna_disease": rd_splits, "rna_drug": rg_splits},
                    out_dir / "splits" / f"seed{seed}", regime, seed)
    # --- NEW (ablation): drug_bridge switch: on | off | randomised ---
    # The RNA-drug edges saved in the splits above are the REAL splits in all
    # modes (kept for audit); `rg_train_mp` below is what actually enters
    # message passing via train_graph_from. RNA-drug pairs are never used as
    # supervision for the disease task in ANY mode (the training loss below
    # is RNA-disease only, exactly as in train.py).
    bridge = str(cfg.get("drug_bridge", "on")).lower()
    if bridge not in ("on", "off", "randomised"):
        raise ValueError(f"drug_bridge must be on|off|randomised, got {bridge!r}")
    rg_train_real = list(rg_splits["train"])
    bridge_info = {"drug_bridge": bridge, "seed": seed, "regime": regime,
                   "rg_train_real_edges": len(rg_train_real)}
    if bridge == "on":
        rg_train_mp = rg_train_real  # current train.py behaviour, unchanged
    elif bridge == "off":
        # RNA-drug edges EXCLUDED from message passing: the graph is built
        # with an empty RNA-drug edge set (both directions), so drug nodes
        # receive/send no messages. Log line below states the count = 0.
        rg_train_mp = []
    else:  # randomised: degree-matched random rewiring of the train edges
        rg_train_mp, rw_stats = rewire_degree_preserving(rg_train_real, seed)
        bridge_info.update(rw_stats)
        # Overlap audit: rewired edges vs the REAL full RNA-drug edge set and
        # vs the real held-out (val+test) pairs specifically. Overlap with
        # real edges should be at chance level only; both counts are logged
        # and persisted, never silently assumed.
        rewired_set = set(map(tuple, rg_train_mp))
        heldout_rg = set(map(tuple, rg_splits["val"])) | set(map(tuple, rg_splits["test"]))
        bridge_info["overlap_rewired_vs_real_full"] = len(rewired_set & set(map(tuple, rg_all)))
        bridge_info["overlap_rewired_vs_real_heldout"] = len(rewired_set & heldout_rg)
        # Chance level for those overlaps under stub matching: a specific
        # pair (a, b) is hit with probability ~ deg(a)*deg(b)/M (train
        # degrees, M = #train edges), so E[overlap] = sum of that over the
        # real set in question. Observed ~= expected => chance only. (With
        # only ~178 drugs and hub degrees up to ~500, the RAW chance overlap
        # is large -- the comparison, not the raw count, is the check.)
        deg_rna = Counter(a for a, _ in rg_train_real)
        deg_drug = Counter(b for _, b in rg_train_real)
        m = len(rg_train_real)
        bridge_info["overlap_expected_chance_full"] = round(
            sum(deg_rna[a] * deg_drug[b] / m for a, b in set(map(tuple, rg_all))), 1)
        bridge_info["overlap_expected_chance_heldout"] = round(
            sum(deg_rna[a] * deg_drug[b] / m for a, b in heldout_rg), 1)
        (out_dir / "splits" / f"seed{seed}" / "rna_drug_train_rewired.json").write_text(
            json.dumps(sorted(map(list, rg_train_mp))))
    bridge_info["drug_edges_in_message_passing"] = len(rg_train_mp)
    print(f"seed={seed} drug_bridge={bridge}: drug edges in message passing = "
          f"{len(rg_train_mp)} (real RNA-drug train edges = {len(rg_train_real)})", flush=True)
    if bridge == "randomised":
        print(f"seed={seed} rewiring: degree max|dev|={bridge_info['degree_max_abs_deviation']} "
              f"mean|dev|={bridge_info['degree_mean_abs_deviation']:.4f} "
              f"duplicates={bridge_info['duplicate_edges_remaining']} "
              f"overlap vs real full={bridge_info['overlap_rewired_vs_real_full']} "
              f"(chance ~{bridge_info['overlap_expected_chance_full']}) "
              f"overlap vs real held-out={bridge_info['overlap_rewired_vs_real_heldout']} "
              f"(chance ~{bridge_info['overlap_expected_chance_heldout']})", flush=True)
    (out_dir / f"bridge_info_seed{seed}.json").write_text(json.dumps(bridge_info, indent=2))
    g = train_graph_from(data, rd_splits["train"], rg_train_mp)
    n_rna, n_dis = data["rna"].num_nodes, data["disease"].num_nodes
    # C3 fix: training negatives may not touch held-out nodes (cold regimes).
    # Held-out nodes are defined by the COLD assignment of the primary task
    # only (val/test node assignments in rd_splits); in cold regimes those
    # nodes are by construction absent from rd train, and C2 forces them out
    # of rg train in cold_rna.
    # PHASE2: under both_cold that splits-derived definition is NOT used --
    # a held-out node whose pairs were all excluded-mixed appears in no
    # val/test pair, so the held sets come from bc_meta instead (exactly
    # per both_cold_splits.py's docstring).
    if regime == "both_cold":
        held_rna = set(bc_meta["held_rna_test"]) | set(bc_meta["held_rna_val"])
        held_dis = set(bc_meta["held_disease_test"]) | set(bc_meta["held_disease_val"])
    else:
        held_rna = set(cold_node_assignments(rd_splits, col=0)) if regime == "cold_rna" else set()
        held_dis = set(cold_node_assignments(rd_splits, col=1)) if regime == "cold_disease" else set()
    train_kw = dict(train_pos=rd_splits["train"],  # M1: train-only degrees
                    allowed_rna=[r for r in range(n_rna) if r not in held_rna],
                    allowed_target=[d for d in range(n_dis) if d not in held_dis])
    # C1 fix: independent RNG stream per split (distinct derived seeds) AND
    # each split's sampled negatives are added to the forbidden set of the
    # next splits, so disjointness is guaranteed by construction, not luck;
    # the assert below verifies it.
    split_offsets = {"train": 101, "val": 202, "test": 303}
    # PHASE2: under both_cold, negatives come from
    # sample_negatives_both_cold(...) with bc_meta, as both_cold_splits.py's
    # docstring directs: train negatives exclude every held-out node on
    # BOTH axes (via the meta held sets), val/test negatives stay per-query,
    # and the C1 derived seeds + disjointness assert live inside that
    # helper. The non-both_cold path below is unchanged.
    if regime == "both_cold":
        neg = sample_negatives_both_cold(rd_splits, rd_all, n_rna, n_dis, seed,
                                         bc_meta, neg_ratio=cfg["neg_ratio"],
                                         neg_strategy=cfg["neg_strategy"])
    else:
        neg, already = {}, list(rd_all)
        for k in ("train", "val", "test"):
            if k == "train":
                neg[k] = sample_negatives(rd_splits[k], n_rna, n_dis, cfg["neg_ratio"],
                                          cfg["neg_strategy"], seed * 1000 + split_offsets[k],
                                          all_pos=already, **train_kw)
            else:
                # val/test negatives are PER QUERY (same RNA as each positive),
                # so per-query ranking metrics always have candidates (C4).
                neg[k] = sample_query_negatives(rd_splits[k], n_dis, cfg["neg_ratio"],
                                                cfg["neg_strategy"], seed * 1000 + split_offsets[k],
                                                all_pos=already, train_pos=rd_splits["train"])
            already = already + neg[k]
        assert_negative_sets_disjoint(neg)
    print(f"seed={seed} negatives disjoint across splits OK "
          f"(train={len(neg['train'])} val={len(neg['val'])} test={len(neg['test'])}); "
          f"held-out rna={sorted(held_rna)} disease={sorted(held_dis)} excluded from train negatives")
    # PHASE2: in_dims wired from config keys rna_dim / drug_dim /
    # disease_dim (defaults 640/384/128 = FM dims; similarity runs set
    # 2483/384/1094). main() validates all three against the loaded graph.
    model = ASMSGv2(hidden_channels=cfg["hidden"], dropout=cfg["dropout"],
                    ssl=cfg["ssl"], gated_fusion=cfg["gated_fusion"],
                    in_dims={"rna": cfg.get("rna_dim", 640),
                             "drug": cfg.get("drug_dim", 384),
                             "disease": cfg.get("disease_dim", 128)})
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    lossf = torch.nn.BCEWithLogitsLoss()
    best_aupr, best_state, bad = -1.0, None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); opt.zero_grad()
        h = model(g.x_dict, g.edge_index_dict)
        def logits(pairs):
            r = torch.tensor([p[0] for p in pairs]); t = torch.tensor([p[1] for p in pairs])
            return model.predict_link(h["rna"][r], h["disease"][t])
        pos, ng = rd_splits["train"], neg["train"]
        y = torch.cat([torch.ones(len(pos)), torch.zeros(len(ng))])
        loss = lossf(torch.cat([logits(pos), logits(ng)]), y)
        if cfg["ssl"]:
            loss = loss + cfg.get("ssl_weight", 0.1) * model.ssl_loss(g.x_dict, g.edge_index_dict)
        loss.backward(); opt.step()
        vm = evaluate(model, g, rd_splits["val"], neg["val"], "disease")
        print(f"seed={seed} epoch={epoch} loss={loss.item():.4f} val_AUC={vm['AUC']:.4f} val_AUPR={vm['AUPR']:.4f}", flush=True)
        if vm["AUPR"] > best_aupr:
            best_aupr, best_state, bad = vm["AUPR"], copy.deepcopy(model.state_dict()), 0
            torch.save(best_state, out_dir / f"best_model_seed{seed}.pt")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"seed={seed} early stop at epoch {epoch}"); break
    if best_state is not None:
        model.load_state_dict(best_state)
    tm = evaluate(model, g, rd_splits["test"], neg["test"], "disease")
    print(f"seed={seed} TEST {json.dumps({k: round(v, 4) for k, v in tm.items()})}")
    # NEW (ablation): persist this seed's test predictions alongside results.
    save_test_predictions(model, g, rd_splits["test"], neg["test"], seed,
                          out_dir / f"test_predictions_seed{seed}.csv")
    return tm

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    ap.add_argument("--graph", type=Path, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seeds", type=str, default=None)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    if a.epochs: cfg["epochs"] = a.epochs
    if a.seeds: cfg["seeds"] = [int(x) for x in a.seeds.split(",")]
    # NEW (ablation): optional config key `output_dir` (relative to ROOT) so
    # each grid run writes to its own folder; default unchanged (outputs/).
    out_dir = ROOT / cfg["output_dir"] if cfg.get("output_dir") else ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.synthetic:
        from build_hetero_graph_v2 import build
        # M6 fix: cfg data_seed / disease_dim are wired in here (builder seed
        # and disease feature width for the synthetic graph).
        data, _ = build(Path("."), out_dir / "synthetic", seed=cfg["data_seed"],
                        disease_dim=cfg["disease_dim"], synthetic=True)
    else:
        # NEW (ablation): config key `graph` (relative to ROOT) honoured when
        # --graph is not passed; train.py's default path is unchanged.
        graph_path = a.graph or (ROOT / cfg["graph"] if cfg.get("graph")
                                 else ROOT / "outputs" / "asmsg_hetero_graph_v2.pt")
        data = torch.load(graph_path, weights_only=False)
    # M6 fix: disease_dim is also enforced against a prebuilt graph.
    actual_dis_dim = data["disease"].x.shape[1]
    if actual_dis_dim != cfg["disease_dim"]:
        raise ValueError(f"config disease_dim={cfg['disease_dim']} but graph disease "
                         f"features have dim {actual_dis_dim}; rebuild the graph or fix the config")
    # PHASE2: rna_dim / drug_dim are enforced the same way (config value if
    # present, else the FM default), so a similarity config cannot silently
    # run against the FM graph or vice versa.
    for _node, _key, _default in (("rna", "rna_dim", 640), ("drug", "drug_dim", 384)):
        _want, _actual = cfg.get(_key, _default), data[_node].x.shape[1]
        if _actual != _want:
            raise ValueError(f"config {_key}={_want} but graph {_node} "
                             f"features have dim {_actual}; rebuild the graph or fix the config")
    def pairs(et):
        ei = data[et].edge_index
        return sorted(set(zip(ei[0].tolist(), ei[1].tolist())))
    rd_all = pairs(("rna", "associates_with", "disease"))
    rg_all = pairs(("rna", "interacts_with", "drug"))
    print(f"Training on UNIQUE pairs: rna-disease={len(rd_all)} rna-drug={len(rg_all)} regime={cfg['regime']}")
    t0 = time.time(); results = []
    for s in cfg["seeds"]:
        results.append(run_one_seed(cfg, data, rd_all, rg_all, s, out_dir))
    keys = results[0].keys()
    summary = {k: {"mean": float(np.mean([r[k] for r in results])),
                   # sample std (ddof=1), not population std; 0.0 for a single seed
                   "std": float(np.std([r[k] for r in results], ddof=1)) if len(results) > 1 else 0.0}
               for k in keys}
    print("MEAN±STD:", json.dumps({k: f"{v['mean']:.4f}±{v['std']:.4f}" for k, v in summary.items()}))
    (out_dir / "results.json").write_text(json.dumps(
        {"per_seed": results, "mean_std": summary, "regime": cfg["regime"],
         "drug_bridge": str(cfg.get("drug_bridge", "on")).lower(),  # NEW (ablation)
         "seconds": round(time.time() - t0, 1)}, indent=2))
    print(f"Results -> {out_dir/'results.json'}")

if __name__ == "__main__":
    main()
