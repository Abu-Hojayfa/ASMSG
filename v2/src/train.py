"""Train ASMSG v2 for RNA-disease link prediction (primary task).

Usage:
  python src/train.py --config configs/default.yaml
  python src/train.py --synthetic --epochs 3 --seeds 42   # smoke test

Message passing uses ONLY train-split edges (both edge types, so the graph
structure the encoder sees contains no val/test RNA-disease pairs; RNA-drug
edges are split the same way and also restricted to train).
Early stopping on val AUPR; best checkpoint -> outputs/best_model_seed<N>.pt
Per-seed test metrics + mean±std -> outputs/results.json
"""
import argparse, copy, json, sys, time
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
from asmsg_model_v2 import ASMSGv2  # noqa: E402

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

def run_one_seed(cfg, data, rd_all, rg_all, seed, out_dir):
    set_seed(seed)
    regime = cfg["regime"]
    rd_splits = split_edges(rd_all, regime, seed, cfg["val_frac"], cfg["test_frac"])
    # C2 fix: propagate the cold split to the RNA-drug task. In cold_rna,
    # held-out RNAs are forced into the same val/test split for RNA-drug and
    # can never appear in RNA-drug TRAIN edges (message passing or otherwise).
    if regime == "cold_rna":
        forced = cold_node_assignments(rd_splits, col=0)
        rg_splits = split_edges(rg_all, "random", seed, cfg["val_frac"], cfg["test_frac"],
                                forced_node_split=forced, forced_col=0)
    else:
        rg_splits = split_edges(rg_all, "random", seed, cfg["val_frac"], cfg["test_frac"])
    # M2 fix: persist splits for EVERY seed, in a per-seed subdirectory.
    save_splits({"rna_disease": rd_splits, "rna_drug": rg_splits},
                out_dir / "splits" / f"seed{seed}", regime, seed)
    g = train_graph_from(data, rd_splits["train"], rg_splits["train"])
    n_rna, n_dis = data["rna"].num_nodes, data["disease"].num_nodes
    # C3 fix: training negatives may not touch held-out nodes (cold regimes).
    # Held-out nodes are defined by the COLD assignment of the primary task
    # only (val/test node assignments in rd_splits); in cold regimes those
    # nodes are by construction absent from rd train, and C2 forces them out
    # of rg train in cold_rna.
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
    model = ASMSGv2(hidden_channels=cfg["hidden"], dropout=cfg["dropout"],
                    ssl=cfg["ssl"], gated_fusion=cfg["gated_fusion"])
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
    out_dir = ROOT / "outputs"; out_dir.mkdir(exist_ok=True)
    if a.synthetic:
        from build_hetero_graph_v2 import build
        # M6 fix: cfg data_seed / disease_dim are wired in here (builder seed
        # and disease feature width for the synthetic graph).
        data, _ = build(Path("."), out_dir / "synthetic", seed=cfg["data_seed"],
                        disease_dim=cfg["disease_dim"], synthetic=True)
    else:
        graph_path = a.graph or (ROOT / "outputs" / "asmsg_hetero_graph_v2.pt")
        data = torch.load(graph_path, weights_only=False)
    # M6 fix: disease_dim is also enforced against a prebuilt graph.
    actual_dis_dim = data["disease"].x.shape[1]
    if actual_dis_dim != cfg["disease_dim"]:
        raise ValueError(f"config disease_dim={cfg['disease_dim']} but graph disease "
                         f"features have dim {actual_dis_dim}; rebuild the graph or fix the config")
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
         "seconds": round(time.time() - t0, 1)}, indent=2))
    print(f"Results -> {out_dir/'results.json'}")

if __name__ == "__main__":
    main()
