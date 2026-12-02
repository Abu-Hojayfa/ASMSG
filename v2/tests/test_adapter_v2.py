"""Tests for the dataset-v2 adapter (build_graph_from_dataset_v2.py).

Run (after building the adapter graph):
  <venv>/bin/python tests/test_adapter_v2.py
Rebuilds the graph into a temp dir from the real dataset-v2 CSVs, then
checks counts against the CSVs themselves (computed independently here),
feature alignment against the .npy matrices, reverse-edge symmetry and
NaN-freedom. Prints one PASS line per check; failures raise AssertionError.
Expected headline numbers (verified dataset-v2): 29,953 RNA nodes (1,094
feature-bearing), 1,473 drugs (1,354 feature-bearing), 2,483 diseases,
79,903 RNA-disease rows / 79,384 unique pairs, 25,648 RNA-drug rows.
Population restriction (documented in ADAPTER_V2.md): only feature-bearing
RNA/drug nodes enter the graph -> 47,192 unique RNA-disease pairs and
7,232 unique RNA-drug pairs survive.
"""
import sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = ROOT.parents[1]
sys.path.insert(0, str(ROOT / "src" / "graph"))
from build_graph_from_dataset_v2 import build  # noqa: E402

DS = HIDDEN / "dataset-v2"
FEAT = ROOT.parent / "repo" / "features"

def truthy(s):
    return str(s).strip().lower() in ("true", "1", "t", "yes")

def main():
    out = Path(tempfile.mkdtemp(prefix="adapter_v2_test_"))
    data, stats = build(DS, FEAT, out, seed=42, disease_dim=128)

    rna = pd.read_csv(DS / "nodes_rna.csv", dtype=str)
    drug = pd.read_csv(DS / "nodes_drug.csv", dtype=str)
    dis = pd.read_csv(DS / "nodes_disease.csv", dtype=str)
    rd = pd.read_csv(DS / "edges_rna_disease.csv", dtype=str)
    rg = pd.read_csv(DS / "edges_rna_drug.csv", dtype=str)
    rna_feat = rna[rna["has_rnafm_feature"].map(truthy)]
    drug_feat = drug[drug["has_chemberta_feature"].map(truthy)]
    rna_ids = set(rna_feat["rna_id"]); drug_ids = set(drug_feat["drug_id"])
    exp_rd_pairs = {(r, d) for r, d in zip(rd["rna_id"], rd["disease_id"]) if r in rna_ids}
    exp_rg_pairs = {(r, d) for r, d in zip(rg["rna_id"], rg["drug_id"])
                    if r in rna_ids and d in drug_ids}
    assert len(exp_rd_pairs) == 47192 and len(exp_rg_pairs) == 7232, \
        (len(exp_rd_pairs), len(exp_rg_pairs))

    # (a) node + edge counts per type/relation == CSV counts adjusted ONLY
    #     by the documented population restriction; reverse = forward count.
    assert data["rna"].num_nodes == len(rna_feat) == 1094
    assert data["drug"].num_nodes == len(drug_feat) == 1354
    assert data["disease"].num_nodes == len(dis) == 2483
    fwd_rd = data["rna", "associates_with", "disease"].edge_index
    fwd_rg = data["rna", "interacts_with", "drug"].edge_index
    rev_rd = data["disease", "rev_associates_with", "rna"].edge_index
    rev_rg = data["drug", "rev_interacts_with", "rna"].edge_index
    assert fwd_rd.shape[1] == len(exp_rd_pairs) and rev_rd.shape[1] == len(exp_rd_pairs)
    assert fwd_rg.shape[1] == len(exp_rg_pairs) and rev_rg.shape[1] == len(exp_rg_pairs)
    print(f"PASS (a) counts: rna=1094 drug=1354 disease=2483; "
          f"rna-disease fwd/rev={fwd_rd.shape[1]}/{rev_rd.shape[1]}, "
          f"rna-drug fwd/rev={fwd_rg.shape[1]}/{rev_rg.shape[1]}")

    # (b) unique RNA-disease pairs in graph == 79,384 adjusted only by the
    #     restriction (79,384 - 32,192 pairs whose RNA is featureless).
    order_rna = pd.read_csv(out / "rna_nodes_order.csv", dtype=str)
    order_dis = pd.read_csv(out / "disease_nodes_order.csv", dtype=str)
    gi2rna = dict(enumerate(order_rna["rna_id"]))
    gi2dis = dict(enumerate(order_dis["disease_id"]))
    graph_pairs = {(gi2rna[int(r)], gi2dis[int(d)])
                   for r, d in zip(fwd_rd[0].tolist(), fwd_rd[1].tolist())}
    assert graph_pairs == exp_rd_pairs
    assert len(graph_pairs) == 79384 - 32192 == 47192
    print("PASS (b) unique RNA-disease pairs in graph == 47,192 "
          "(79,384 dataset-wide minus 32,192 featureless-RNA pairs, nothing else lost)")

    # (c) feature alignment: 10 random feature-bearing RNAs / 5 drugs --
    #     adapter row == .npy row at that node's feature_index.
    rng = np.random.RandomState(0)
    rna_mat = np.load(FEAT / "rna_features_rnafm.npy")
    drug_mat = np.load(FEAT / "drug_features_chemberta.npy")
    fi_rna = order_rna["feature_index"].astype(int).to_numpy()
    for gi in rng.choice(len(order_rna), size=10, replace=False):
        assert np.allclose(data["rna"].x[int(gi)].numpy(), rna_mat[fi_rna[int(gi)]])
    order_drug = pd.read_csv(out / "drug_nodes_order.csv", dtype=str)
    fi_drug = order_drug["feature_index"].astype(int).to_numpy()
    for gi in rng.choice(len(order_drug), size=5, replace=False):
        assert np.allclose(data["drug"].x[int(gi)].numpy(), drug_mat[fi_drug[int(gi)]])
    print("PASS (c) feature alignment: 10/10 RNA rows and 5/5 drug rows equal "
          "the .npy row at their feature_index")

    # (d) reverse-edge symmetry for both relations.
    assert set(zip(rev_rd[0].tolist(), rev_rd[1].tolist())) == \
        {(d, r) for r, d in zip(fwd_rd[0].tolist(), fwd_rd[1].tolist())}
    assert set(zip(rev_rg[0].tolist(), rev_rg[1].tolist())) == \
        {(d, r) for r, d in zip(fwd_rg[0].tolist(), fwd_rg[1].tolist())}
    print("PASS (d) reverse-edge symmetry: rev edge set == transposed forward set, both relations")

    # (e) no NaNs in any feature/edge tensor.
    for nt in ("rna", "drug", "disease"):
        assert not torch.isnan(data[nt].x).any(), nt
    for et in data.edge_types:
        assert not torch.isnan(data[et].edge_index.float()).any(), et
    print("PASS (e) no NaNs in rna/drug/disease features or any edge_index")

    # sidecar sanity: one row per unique forward edge, keyed by position.
    side_rd = pd.read_csv(out / "edge_attributes_rna_disease.csv")
    side_rg = pd.read_csv(out / "edge_attributes_rna_drug.csv")
    assert len(side_rd) == len(exp_rd_pairs) and len(side_rg) == len(exp_rg_pairs)
    assert side_rd["edge_position"].tolist() == list(range(len(side_rd)))
    assert int(side_rd["n_source_rows"].sum()) == int((rd["rna_id"].isin(rna_ids)).sum())
    assert bool(side_rd["arm_ambiguous_any"].any())
    assert set(side_rg["phenotype_effects"]) <= {"resistant", "sensitive", "resistant;sensitive"}
    print(f"PASS sidecars: {len(side_rd)} disease-edge rows / {len(side_rg)} drug-edge rows, "
          "positions 0..N-1, source rows fully accounted for, arm_ambiguous + phenotype_effect preserved")
    print("ALL ADAPTER TESTS PASSED")

if __name__ == "__main__":
    main()
