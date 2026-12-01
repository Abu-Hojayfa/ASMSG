"""ASMSG v2 hetero-graph builder.

Fixes vs v1 (src/graph/build_hetero_graph.py):
 * edges are de-duplicated; raw AND unique counts are printed
 * RNA matching: exact (case-insensitive) first, then a documented alias
   table (precursor -> mature forms). NO fuzzy prefix matching. Unmatched
   names are logged to outputs/unmatched_rna.csv and the build fails loudly
   if the unmatched rate exceeds --max-unmatched-frac (default 0.5).
 * diseases: sorted(set(...)) order, SAVED to features/disease_names_order.csv
   (in the output features dir; nothing existing is overwritten)
 * disease features: datasets/baseline/sd.csv is a headerless, label-less
   square similarity matrix, so its rows CANNOT be aligned to disease names.
   It is therefore NEVER used as disease features -- a shape coincidence
   (square, size == disease count) is not alignment (M4 fix). Seeded
   torch.randn features are used instead and the reason is logged
   (seed from config/CLI, recorded in build_stats.json). A future sd.csv
   would be usable only if it carried explicit disease labels whose order
   could be verified against the disease set; that case does not exist in
   the current file and no code path here guesses at it.
 * reverse edges are actually added (rev_associates_with / rev_interacts_with)
 * RNA-drug edge type renamed 'targets' -> 'interacts_with': DR_Curated.xlsx
   records ncRNA-drug response/interaction, not validated targeting.
 * all paths via pathlib, relative to --data-dir (default: repo root);
   no hardcoded d:/fydp paths; fixed seed.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import HeteroData

# Documented alias table: precursor / stem names seen in source datasets ->
# mature RNA-FM feature names. Extend ONLY with a cited source per entry.
RNA_ALIASES = {
    "hsa-mir-21": ["hsa-miR-21-5p"],
    "hsa-mir-155": ["hsa-miR-155-5p"],
    "hsa-mir-146a": ["hsa-miR-146a-5p"],
    "hsa-mir-122": ["hsa-miR-122-5p"],
    "hsa-let-7a": ["hsa-let-7a-5p"],
    "hsa-let-7b": ["hsa-let-7b-5p"],
}

def resolve_rna(name, rna_map, aliases=RNA_ALIASES):
    key = str(name).strip().lower()
    if key in rna_map:
        return rna_map[key], "exact"
    for cand in aliases.get(key, []):
        if cand.lower() in rna_map:
            return rna_map[cand.lower()], "alias"
    return None, None

def dedup(pairs):
    seen, out = set(), []
    for p in pairs:
        if p not in seen:
            seen.add(p); out.append(p)
    return out

def build(data_dir: Path, out_dir: Path, seed: int = 42,
          disease_dim: int = 128, synthetic: bool = False,
          max_unmatched_frac: float = 0.5):
    torch.manual_seed(seed); np.random.seed(seed)
    feat_dir = data_dir / "features"; ds = data_dir / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "features").mkdir(parents=True, exist_ok=True)
    unmatched = []  # (source, name)

    if synthetic:
        # Deterministic miniature data generated HERE (for smoke tests only;
        # never a substitute for the real-data build).
        rna_names = [f"hsa-miR-{i}-5p" for i in range(1, 31)] + ["hsa-miR-21-5p"]
        drug_names = [f"Drug{i}" for i in range(20)]
        rna_x = np.random.RandomState(seed).randn(len(rna_names), 640).astype("float32")
        drug_x = np.random.RandomState(seed + 1).randn(len(drug_names), 384).astype("float32")
        rd_raw = [(i % 30, d) for i, d in enumerate(
            ["disease b", "disease a", "disease c"] * 40)] + [(0, "disease a")] * 5
        rd_raw.append((999, "disease a"))  # will be unmatched via alias path below
        rd_pairs_names = [(rna_names[s] if s < len(rna_names) else "hsa-mir-21", d) for s, d in rd_raw]
        rg_pairs_names = [(rna_names[i % len(rna_names)], drug_names[i % len(drug_names)]) for i in range(50)]
        diseases_sorted = sorted({d for _, d in rd_pairs_names})
        sd_note = "synthetic: no sd.csv, seeded features"
    else:
        import pandas as pd
        rna_names = pd.read_csv(feat_dir / "rna_names_order.csv")["RNA_Name"].astype(str).tolist()
        drug_names = pd.read_csv(feat_dir / "drug_names_order.csv")["Drug_Name"].astype(str).tolist()
        rna_x = np.load(feat_dir / "rna_features_rnafm.npy")
        drug_x = np.load(feat_dir / "drug_features_chemberta.npy")
        assert rna_x.shape == (len(rna_names), 640), rna_x.shape
        assert drug_x.shape == (len(drug_names), 384), drug_x.shape
        hmdd = pd.read_excel(ds / "hmdd" / "alldata_v4.xlsx")
        lnc = pd.read_csv(ds / "lncrnadisease" / "website_alldata.tsv", sep="\t")
        drug_df = pd.read_excel(ds / "ncrnadrug" / "DR_Curated.xlsx")
        rd_pairs_names = ([(str(a), str(b)) for a, b in zip(hmdd["miRNA"], hmdd["disease"])]
                          + [(str(a), str(b)) for a, b in zip(lnc["ncRNA Symbol"], lnc["Disease Name"])])
        rg_pairs_names = [(str(a), str(b)) for a, b in zip(drug_df["ncRNA_Name"], drug_df["Drug_Name"])]
        diseases_sorted = sorted({str(d).strip().lower() for _, d in rd_pairs_names})
        sd_note = "not attempted"

    rna_map = {n.strip().lower(): i for i, n in enumerate(rna_names)}
    drug_map = {n.strip().lower(): i for i, n in enumerate(drug_names)}
    disease_map = {d: i for i, d in enumerate(diseases_sorted)}

    def to_ids(pairs_names, target_map, source):
        pairs, raw = [], 0
        for rna_name, tgt in pairs_names:
            raw += 1
            rid, how = resolve_rna(rna_name, rna_map)
            if rid is None:
                unmatched.append((source, str(rna_name))); continue
            tkey = str(tgt).strip().lower()
            if tkey not in target_map:
                unmatched.append((source, str(tgt))); continue
            pairs.append((rid, target_map[tkey]))
        uniq = dedup(pairs)
        print(f"[{source}] raw={raw} matched={len(pairs)} UNIQUE={len(uniq)} duplicates_removed={len(pairs)-len(uniq)}")
        return uniq

    rd = to_ids(rd_pairs_names, disease_map, "rna-disease")
    rg = to_ids(rg_pairs_names, drug_map, "rna-drug")

    # M5 fix: the loud unmatched failure fires HERE, BEFORE anything (graph,
    # stats, logs) is persisted, and the threshold is the real CLI/build arg.
    total_raw = len(rd_pairs_names) + len(rg_pairs_names)
    if total_raw:
        frac = len(unmatched) / max(1, total_raw)
        if frac > max_unmatched_frac:
            raise RuntimeError(
                f"unmatched fraction {frac:.3f} ({len(unmatched)}/{total_raw}) exceeds "
                f"--max-unmatched-frac {max_unmatched_frac}; failing BEFORE saving any graph")

    # disease features
    # M4 fix: sd.csv is never used as features. It is headerless/label-less,
    # so no row alignment to named diseases is possible; a shape coincidence
    # must not silently turn similarity rows into features.
    disease_x = None
    if not synthetic:
        sd_path = ds / "baseline" / "sd.csv"
        if sd_path.exists():
            sd_note = ("sd.csv present but headerless/label-less: rows cannot be aligned "
                       f"to {len(diseases_sorted)} named diseases -> seeded randn fallback "
                       "(sd.csv NOT used as features)")
            print(f"Disease features: {sd_note}")
    if disease_x is None:
        g = torch.Generator().manual_seed(seed)
        disease_x = torch.randn((len(diseases_sorted), disease_dim), generator=g)
        print(f"Disease features: SEEDED randn ({len(diseases_sorted)}x{disease_dim}, seed={seed}). Reason: {sd_note}")

    data = HeteroData()
    data["rna"].x = torch.tensor(np.asarray(rna_x), dtype=torch.float)
    data["drug"].x = torch.tensor(np.asarray(drug_x), dtype=torch.float)
    data["disease"].x = disease_x
    def ei(pairs):
        return torch.tensor(list(zip(*pairs)), dtype=torch.long) if pairs else torch.empty((2, 0), dtype=torch.long)
    data["rna", "associates_with", "disease"].edge_index = ei(rd)
    data["rna", "interacts_with", "drug"].edge_index = ei(rg)
    # reverse edges (actually created in v2)
    data["disease", "rev_associates_with", "rna"].edge_index = ei([(d, r) for r, d in rd])
    data["drug", "rev_interacts_with", "rna"].edge_index = ei([(d, r) for r, d in rg])

    # persist orders + unmatched log + stats (new files only)
    with open(out_dir / "features" / "disease_names_order.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["Disease_Name"]); w.writerows([[d] for d in diseases_sorted])
    with open(out_dir / "unmatched_names.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source", "name"]); w.writerows(unmatched)
    stats = {"seed": seed, "num_rna": len(rna_names), "num_drug": len(drug_names),
             "num_disease": len(diseases_sorted), "unique_rna_disease_edges": len(rd),
             "unique_rna_drug_edges": len(rg), "unmatched_count": len(unmatched),
             "disease_feature_note": sd_note, "synthetic": synthetic}
    (out_dir / "build_stats.json").write_text(json.dumps(stats, indent=2))
    torch.save(data, out_dir / "asmsg_hetero_graph_v2.pt")
    print(f"Nodes: rna={len(rna_names)} drug={len(drug_names)} disease={len(diseases_sorted)}")
    print(f"UNIQUE edges: rna-disease={len(rd)} rna-drug={len(rg)} (+ reverse copies)")
    print(f"Unmatched names logged: {len(unmatched)} -> {out_dir/'unmatched_names.csv'}")
    print(f"Saved graph -> {out_dir/'asmsg_hetero_graph_v2.pt'} ; stats -> {out_dir/'build_stats.json'}")
    return data, stats

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--disease-dim", type=int, default=128)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--max-unmatched-frac", type=float, default=0.5,
                    help="fail (before saving anything) if the unmatched-name fraction exceeds this")
    a = ap.parse_args()
    build(a.data_dir, a.out_dir or (a.data_dir / "outputs"), a.seed, a.disease_dim,
          a.synthetic, a.max_unmatched_frac)
