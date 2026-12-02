"""Similarity-feature graph builder for the ASMSG v2 FM-vs-similarity
ablation (ARM 2). NEW FILE -- the existing adapter
(build_graph_from_dataset_v2.py) is NOT edited or replaced.

Strategy (identity by construction): load the adapter's base graph
(outputs/dataset_v2/asmsg_hetero_graph_dataset_v2.pt), replace ONLY
  data["rna"].x      <- GIP features for one (seed, regime)
  data["disease"].x  <- GIP features for the same (seed, regime)
and keep everything else byte-identical: drug.x (ChemBERTa 384-d), all four
edge_index tensors, node counts and node order. The builder ASSERTS drug.x
and every edge_index are unchanged before saving, and writes
build_stats_similarity.json recording those checks.

Because GIP features are split-specific, the output graph is also
split-specific: outputs/features_similarity/<regime>_seed<seed>/
asmsg_hetero_graph_similarity[_seqsim].pt -- never a single global graph.

--variant gip       : rna.x = rna_gip_features.npy (R x D), disease GIP.
--variant gip_seqsim: rna.x = rna_features_gip_seqsim.npy (R x (D + R));
                      requires gip_features.py --with-seq-sim for that split.

Usage:
  venv/bin/python src/graph/build_graph_similarity_v2.py \
      --seed 42 --regime random [--variant gip]
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import HeteroData  # noqa: F401  (torch.load needs it)

HERE = Path(__file__).resolve()
V2_ROOT = HERE.parents[2]
DEFAULT_BASE = V2_ROOT / "outputs" / "dataset_v2" / "asmsg_hetero_graph_dataset_v2.pt"
FEAT_ROOT = V2_ROOT / "outputs" / "features_similarity"
EDGE_TYPES = [("rna", "associates_with", "disease"), ("rna", "interacts_with", "drug"),
              ("disease", "rev_associates_with", "rna"), ("drug", "rev_interacts_with", "rna")]


def build(seed, regime, variant="gip", base_graph=DEFAULT_BASE, feat_root=FEAT_ROOT):
    fdir = Path(feat_root) / f"{regime}_seed{seed}"
    meta = json.loads((fdir / "feature_meta.json").read_text())
    if int(meta["seed"]) != int(seed) or str(meta["regime"]) != str(regime):
        raise ValueError(f"feature_meta mismatch in {fdir}: {meta['seed']}/{meta['regime']}")
    rna_file = "rna_gip_features.npy" if variant == "gip" else "rna_features_gip_seqsim.npy"
    data = torch.load(base_graph, weights_only=False)
    drug_x_before = data["drug"].x.clone()
    edges_before = {et: data[et].edge_index.clone() for et in EDGE_TYPES}
    counts_before = {t: data[t].num_nodes for t in ("rna", "drug", "disease")}

    rna_x = np.load(fdir / rna_file)
    dis_x = np.load(fdir / "disease_gip_features.npy")
    assert rna_x.shape[0] == counts_before["rna"], (rna_x.shape, counts_before)
    assert dis_x.shape[0] == counts_before["disease"], (dis_x.shape, counts_before)
    assert np.isfinite(rna_x).all() and np.isfinite(dis_x).all(), "NaN/Inf in features"
    data["rna"].x = torch.tensor(rna_x, dtype=torch.float)
    data["disease"].x = torch.tensor(dis_x, dtype=torch.float)

    checks = {
        "drug_x_unchanged": bool(torch.equal(data["drug"].x, drug_x_before)),
        "edge_index_unchanged": {"/".join(et): bool(torch.equal(data[et].edge_index, edges_before[et]))
                                 for et in EDGE_TYPES},
        "node_counts": counts_before,
        "rna_x_shape": list(data["rna"].x.shape),
        "disease_x_shape": list(data["disease"].x.shape),
        "drug_x_shape": list(data["drug"].x.shape),
        "rna_nan": bool(torch.isnan(data["rna"].x).any()),
        "disease_nan": bool(torch.isnan(data["disease"].x).any()),
    }
    assert checks["drug_x_unchanged"] and all(checks["edge_index_unchanged"].values())
    assert not checks["rna_nan"] and not checks["disease_nan"]
    suffix = "" if variant == "gip" else "_seqsim"
    out = fdir / f"asmsg_hetero_graph_similarity{suffix}.pt"
    torch.save(data, out)
    stats = {"builder": "build_graph_similarity_v2.py", "seed": seed, "regime": regime,
             "variant": variant, "base_graph": str(base_graph),
             "feature_dir": str(fdir), "graph_out": str(out), "checks": checks,
             "note": "disease feature source changed seeded-randn(128) -> GIP (this IS "
                     "the disease-side ablation); drug features/edges identical to base."}
    (fdir / f"build_stats_similarity{suffix}.json").write_text(json.dumps(stats, indent=2))
    print(f"similarity graph ({variant}) seed={seed} regime={regime}: "
          f"rna.x={checks['rna_x_shape']} disease.x={checks['disease_x_shape']} "
          f"drug.x={checks['drug_x_shape']} drug/edges unchanged OK -> {out}")
    return out, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--regime", required=True)
    ap.add_argument("--variant", choices=["gip", "gip_seqsim"], default="gip")
    ap.add_argument("--base-graph", type=Path, default=DEFAULT_BASE)
    ap.add_argument("--feat-root", type=Path, default=FEAT_ROOT)
    a = ap.parse_args()
    build(a.seed, a.regime, a.variant, a.base_graph, a.feat_root)
