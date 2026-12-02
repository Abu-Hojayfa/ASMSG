"""Build asmsg_hetero_graph_diseasebert.pt: dataset-v2 hetero graph with ONLY
disease.x replaced by the TRUE PubMedBERT (BiomedBERT) text features.

Source graph : outputs/dataset_v2/asmsg_hetero_graph_dataset_v2.pt
               (disease.x there is the seeded randn dim-128 placeholder)
New features : outputs/disease_features_pubmedbert/disease_features_pubmedbert.npy
               (2483 x 768 float32, microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract
                rev d673b8835373c6fa116d6d8006b33d48734e305d; SapBERT fallback artefacts
                are preserved under .../sapbert_fallback/)
Output       : outputs/disease_features_pubmedbert/asmsg_hetero_graph_diseasebert.pt
               + outputs/disease_features_pubmedbert/graph_diseasebert_build_stats.json

Assertions (hard-fail on any violation):
  - node counts unchanged: rna 1094, drug 1354, disease 2483
  - rna.x and drug.x bit-identical to source
  - disease.x is exactly the new .npy as float32 tensor, shape (2483, 768)
  - ALL edge_index tensors identical (torch.equal) for all 4 edge types:
    (rna,associates_with,disease) 47192, (rna,interacts_with,drug) 7232,
    (disease,rev_associates_with,rna) 47192, (drug,rev_interacts_with,rna) 7232
  - no edge_attr (or any other edge-store key besides edge_index) in source or new graph
Because every edge_index is asserted identical, the position-keyed edge
sidecars in outputs/dataset_v2/ (edge_attributes_rna_disease.csv,
edge_attributes_rna_drug.csv) carry over unchanged to this graph.
"""
import copy, hashlib, json
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve()
V2_ROOT = HERE.parents[2]
SRC_GRAPH = V2_ROOT / "outputs" / "dataset_v2" / "asmsg_hetero_graph_dataset_v2.pt"
FEATS = V2_ROOT / "outputs" / "disease_features_pubmedbert" / "disease_features_pubmedbert.npy"
OUT_DIR = V2_ROOT / "outputs" / "disease_features_pubmedbert"
OUT_GRAPH = OUT_DIR / "asmsg_hetero_graph_diseasebert.pt"
OUT_STATS = OUT_DIR / "graph_diseasebert_build_stats.json"

EXPECTED_NODES = {"rna": 1094, "drug": 1354, "disease": 2483}
EXPECTED_EDGES = {
    ("rna", "associates_with", "disease"): 47192,
    ("rna", "interacts_with", "drug"): 7232,
    ("disease", "rev_associates_with", "rna"): 47192,
    ("drug", "rev_interacts_with", "rna"): 7232,
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    src = torch.load(SRC_GRAPH, weights_only=False)
    feats = np.load(FEATS)
    assert feats.shape == (2483, 768) and feats.dtype == np.float32, (feats.shape, feats.dtype)
    assert np.isfinite(feats).all()

    # Source sanity: node counts, no edge_attr surprises
    assert set(src.node_types) == set(EXPECTED_NODES), src.node_types
    for nt, n in EXPECTED_NODES.items():
        assert src[nt].num_nodes == n, (nt, src[nt].num_nodes)
        assert set(src[nt].keys()) == {"x"}, (nt, list(src[nt].keys()))
    assert set(map(tuple, src.edge_types)) == set(EXPECTED_EDGES), src.edge_types
    for et, m in EXPECTED_EDGES.items():
        store = src[et]
        assert set(store.keys()) == {"edge_index"}, (et, list(store.keys()))  # no edge_attr
        assert store.edge_index.shape == (2, m), (et, store.edge_index.shape)

    new = copy.deepcopy(src)
    new["disease"].x = torch.from_numpy(feats.copy())

    # --- Assertions on the new graph ---
    for nt, n in EXPECTED_NODES.items():
        assert new[nt].num_nodes == n, (nt, new[nt].num_nodes)
    assert torch.equal(new["rna"].x, src["rna"].x), "rna.x changed"
    assert torch.equal(new["drug"].x, src["drug"].x), "drug.x changed"
    assert new["disease"].x.shape == (2483, 768)
    assert torch.equal(new["disease"].x, torch.from_numpy(feats)), "disease.x != npy"
    edge_results = {}
    for et, m in EXPECTED_EDGES.items():
        assert torch.equal(new[et].edge_index, src[et].edge_index), f"edge_index changed: {et}"
        assert set(new[et].keys()) == {"edge_index"}
        edge_results[str(et)] = {"edges": int(new[et].edge_index.shape[1]),
                                 "edge_index_identical_to_source": True,
                                 "edge_attr_present": False}
    torch.save(new, OUT_GRAPH)

    stats = {
        "builder": "build_graph_diseasebert_v2.py",
        "source_graph": str(SRC_GRAPH),
        "source_graph_sha256": sha256_file(SRC_GRAPH),
        "features_npy": str(FEATS),
        "features_npy_sha256": sha256_file(FEATS),
        "features_model": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract @ d673b8835373c6fa116d6d8006b33d48734e305d",
        "output_graph": str(OUT_GRAPH),
        "output_graph_sha256": sha256_file(OUT_GRAPH),
        "changed": "ONLY disease.x replaced: (2483, 128) seeded placeholder -> (2483, 768) BiomedBERT features",
        "node_counts": {nt: int(new[nt].num_nodes) for nt in EXPECTED_NODES},
        "node_feature_shapes": {nt: list(new[nt].x.shape) for nt in EXPECTED_NODES},
        "rna_x_identical_to_source": True,
        "drug_x_identical_to_source": True,
        "edges": edge_results,
        "edge_sidecar_note": ("All edge_index tensors asserted identical to the source graph, so the "
                              "position-keyed edge sidecars in outputs/dataset_v2/ "
                              "(edge_attributes_rna_disease.csv, edge_attributes_rna_drug.csv) "
                              "carry over unchanged."),
    }
    OUT_STATS.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
