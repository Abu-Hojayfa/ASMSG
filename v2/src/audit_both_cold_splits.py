"""Dry-run audit of the both_cold splits (NEW file; NO training).

For each seed in --seeds (default 42,43,44,45,46): builds both-cold splits
from the dataset-v2 graph with src/both_cold_splits.py, persists them via
save_both_cold_splits (same layout as train.py's per-seed split dirs, plus
both_cold_meta.json), samples negatives with the train.py convention, and
checks zero cross-contamination. Prints PASS/FAIL per check per seed and
writes a Markdown + JSON report.

Checks per seed:
  C1 rd_train_no_held_node      no RNA-disease TRAIN pair touches a held-out
                                RNA or disease (val or test slice, either axis)
  C2 rg_train_no_held_rna       no RNA-drug TRAIN pair touches a held-out RNA
                                (RNA-drug has no disease endpoint -- diseases
                                have no drug edges -- so no disease check exists)
  C3 test_pos_not_in_train      no test positive (either relation) is in train
  C4 val_test_disjoint          val and test pair sets disjoint (both relations;
                                also train/val and train/test)
  C5 test_definition            every RNA-disease test pair has RNA in the test
                                RNA slice AND disease in the test disease slice
  C6 val_definition             every RNA-disease val pair has RNA in the val
                                RNA slice AND disease in the val disease slice
  C7 coverage_accounting        train+val+test+excluded_mixed == all unique
                                RNA-disease pairs (nothing silently lost)
  C8 rg_coverage                RNA-drug train+val+test == all unique pairs
  C9 train_neg_no_held_node     sampled TRAIN negatives touch no held-out RNA
                                or disease, and are not known positives
  C10 neg_disjoint              train/val/test negative sets pairwise disjoint
                                (asserted inside the sampler; re-checked here)

Usage:
  ../venv/bin/python src/audit_both_cold_splits.py \
      [--graph outputs/dataset_v2/asmsg_hetero_graph_dataset_v2.pt] \
      [--seeds 42,43,44,45,46] [--val-frac 0.1] [--test-frac 0.1] \
      [--out-dir outputs/both_cold_audit]
Exit code 0 iff every check passes for every seed.
"""
import argparse, json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "graph"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from both_cold_splits import (split_both_cold, save_both_cold_splits,  # noqa: E402
                              sample_negatives_both_cold)

CHECKS = ["rd_train_no_held_node", "rg_train_no_held_rna", "test_pos_not_in_train",
          "val_test_disjoint", "test_definition", "val_definition",
          "coverage_accounting", "rg_coverage", "train_neg_no_held_node",
          "neg_disjoint"]


def audit_one_seed(data, rd_all, rg_all, seed, val_frac, test_frac, splits_root):
    rd, rg, meta = split_both_cold(rd_all, rg_all, seed, val_frac, test_frac)
    save_both_cold_splits(rd, rg, meta, splits_root / f"seed{seed}")
    test_r, val_r = set(meta["held_rna_test"]), set(meta["held_rna_val"])
    test_d, val_d = set(meta["held_disease_test"]), set(meta["held_disease_val"])
    held_r, held_d = test_r | val_r, test_d | val_d
    n_rna, n_dis = data["rna"].num_nodes, data["disease"].num_nodes
    neg = sample_negatives_both_cold(rd, rd_all, n_rna, n_dis, seed, meta,
                                     neg_ratio=1, neg_strategy="uniform")
    rd_tr, rd_va, rd_te = (set(rd[k]) for k in ("train", "val", "test"))
    rg_tr, rg_va, rg_te = (set(rg[k]) for k in ("train", "val", "test"))
    checks = {
        "rd_train_no_held_node": not any(r in held_r or d in held_d for r, d in rd_tr),
        "rg_train_no_held_rna": not any(r in held_r for r, _ in rg_tr),
        "test_pos_not_in_train": not (rd_te & rd_tr) and not (rg_te & rg_tr),
        "val_test_disjoint": (not (rd_va & rd_te) and not (rg_va & rg_te)
                              and not (rd_tr & rd_va) and not (rg_tr & rg_va)),
        "test_definition": all(r in test_r and d in test_d for r, d in rd_te),
        "val_definition": all(r in val_r and d in val_d for r, d in rd_va),
        "coverage_accounting": (len(rd_tr) + len(rd_va) + len(rd_te)
                                + meta["excluded_mixed_rna_disease"] == len(set(rd_all))),
        "rg_coverage": len(rg_tr) + len(rg_va) + len(rg_te) == len(set(rg_all)),
        "train_neg_no_held_node": (not any(r in held_r or d in held_d for r, d in neg["train"])
                                   and not (set(neg["train"]) & set(rd_all))),
        "neg_disjoint": (not (set(neg["train"]) & set(neg["val"]))
                         and not (set(neg["train"]) & set(neg["test"]))
                         and not (set(neg["val"]) & set(neg["test"]))),
    }
    row = {"seed": seed, "held_rna": len(held_r), "held_rna_val": len(val_r),
           "held_rna_test": len(test_r), "held_disease": len(held_d),
           "held_disease_val": len(val_d), "held_disease_test": len(test_d),
           "rd_train": len(rd_tr), "rd_val": len(rd_va), "rd_test": len(rd_te),
           "rd_excluded_mixed": meta["excluded_mixed_rna_disease"],
           "rg_train": len(rg_tr), "rg_val": len(rg_va), "rg_test": len(rg_te),
           "neg_train": len(neg["train"]), "neg_val": len(neg["val"]),
           "neg_test": len(neg["test"]), "checks": checks,
           "all_pass": all(checks.values())}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", type=Path,
                    default=ROOT / "outputs" / "dataset_v2" / "asmsg_hetero_graph_dataset_v2.pt")
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "both_cold_audit")
    a = ap.parse_args()
    data = torch.load(a.graph, weights_only=False)

    def pairs(et):
        ei = data[et].edge_index
        return sorted(set(zip(ei[0].tolist(), ei[1].tolist())))
    rd_all = pairs(("rna", "associates_with", "disease"))
    rg_all = pairs(("rna", "interacts_with", "drug"))
    print(f"graph: rna={data['rna'].num_nodes} drug={data['drug'].num_nodes} "
          f"disease={data['disease'].num_nodes} rd_pairs={len(rd_all)} rg_pairs={len(rg_all)} "
          f"val_frac={a.val_frac} test_frac={a.test_frac}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in [int(x) for x in a.seeds.split(",")]:
        row = audit_one_seed(data, rd_all, rg_all, seed, a.val_frac, a.test_frac,
                             a.out_dir / "splits")
        rows.append(row)
        print(f"\nseed={seed} held_rna={row['held_rna']} (val {row['held_rna_val']} / "
              f"test {row['held_rna_test']}) held_disease={row['held_disease']} "
              f"(val {row['held_disease_val']} / test {row['held_disease_test']})")
        print(f"  rna-disease train={row['rd_train']} val={row['rd_val']} test={row['rd_test']} "
              f"excluded_mixed={row['rd_excluded_mixed']}")
        print(f"  rna-drug    train={row['rg_train']} val={row['rg_val']} test={row['rg_test']}")
        print(f"  negatives   train={row['neg_train']} val={row['neg_val']} test={row['neg_test']}")
        for name in CHECKS:
            print(f"  [{'PASS' if row['checks'][name] else 'FAIL'}] {name}")
    all_pass = all(r["all_pass"] for r in rows)
    print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL'} ({len(rows)} seeds)")

    (a.out_dir / "both_cold_split_audit.json").write_text(json.dumps(
        {"graph": str(a.graph), "val_frac": a.val_frac, "test_frac": a.test_frac,
         "graph_counts": {"rna": data["rna"].num_nodes, "drug": data["drug"].num_nodes,
                          "disease": data["disease"].num_nodes,
                          "rna_disease_pairs": len(rd_all), "rna_drug_pairs": len(rg_all)},
         "per_seed": rows, "all_pass": all_pass}, indent=2))
    lines = ["# Both-cold split audit (dry run, no training)", "",
             f"Graph: `{a.graph.name}` — rna {data['rna'].num_nodes}, drug {data['drug'].num_nodes}, "
             f"disease {data['disease'].num_nodes}; RNA-disease {len(rd_all)} unique pairs, "
             f"RNA-drug {len(rg_all)} pairs. Holdout: val_frac={a.val_frac}, test_frac={a.test_frac} "
             "per axis (mirrors cold_rna/cold_disease).", "",
             "| seed | held RNA (val/test) | held disease (val/test) | RD train | RD val | RD test | "
             "RD excluded-mixed | RG train | RG val | RG test | neg train/val/test | checks |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        n_pass = sum(r["checks"].values())
        lines.append(f"| {r['seed']} | {r['held_rna']} ({r['held_rna_val']}/{r['held_rna_test']}) "
                     f"| {r['held_disease']} ({r['held_disease_val']}/{r['held_disease_test']}) "
                     f"| {r['rd_train']} | {r['rd_val']} | {r['rd_test']} | {r['rd_excluded_mixed']} "
                     f"| {r['rg_train']} | {r['rg_val']} | {r['rg_test']} "
                     f"| {r['neg_train']}/{r['neg_val']}/{r['neg_test']} "
                     f"| {n_pass}/{len(CHECKS)} {'PASS' if r['all_pass'] else 'FAIL'} |")
    lines += ["", "Checks per seed:"]
    for r in rows:
        lines.append(f"- seed {r['seed']}: " + "; ".join(
            f"{n}={'PASS' if r['checks'][n] else 'FAIL'}" for n in CHECKS))
    lines += ["", f"OVERALL: **{'PASS' if all_pass else 'FAIL'}** — no train edge (either relation) "
              "touches a held-out RNA or disease; no test positive appears in train; val/test disjoint; "
              "train negatives touch no held-out node. RNA-drug edges have no disease endpoint "
              "(diseases have no drug edges), so the disease holdout applies to RNA-drug only "
              "indirectly via the shared train graph, never via an RNA-drug pair itself."]
    (a.out_dir / "both_cold_split_audit.md").write_text("\n".join(lines) + "\n")
    print(f"report -> {a.out_dir / 'both_cold_split_audit.md'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
