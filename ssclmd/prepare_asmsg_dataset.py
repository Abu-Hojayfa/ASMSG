import argparse
import os
import numpy as np
import torch

from data_preparation import cosine_similarity, construct_knn_graph

"""Convert ASMSG's asmsg_hetero_graph.pt into SSCLMD-compatible dataset_asmsg/ files."""


def prepare_asmsg_dataset(graph_path="../asmsg/features/asmsg_hetero_graph.pt",
                          out_dir="dataset_asmsg",
                          num_neg=100000,
                          seed=0,
                          top_k=22):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Loading ASMSG graph from {graph_path}...")
    graph = torch.load(graph_path, map_location="cpu", weights_only=False)

    rna_x = graph["rna"].x.numpy()
    dis_x = graph["disease"].x.numpy()
    num_mi = rna_x.shape[0]
    num_dis = dis_x.shape[0]

    edge_index = graph["rna", "associates_with", "disease"].edge_index.numpy()
    # Deduplicate (rna_idx, disease_idx) pairs deterministically
    unique_pairs = sorted(set(zip(edge_index[0].tolist(), edge_index[1].tolist())))
    pos_array = np.array(unique_pairs, dtype=np.int64)
    print(f"Entities: miRNA={num_mi}, disease={num_dis} | Unique RNA-Disease edges: {len(pos_array)}")

    # Binary miRNA-disease association matrix
    m_d = np.zeros((num_mi, num_dis), dtype=np.float32)
    m_d[pos_array[:, 0], pos_array[:, 1]] = 1.0

    # Sample deterministic unobserved negative pairs
    rng = np.random.default_rng(seed)
    pos_set = set(unique_pairs)
    neg_pairs = []
    seen_neg = set()
    while len(neg_pairs) < num_neg:
        r = int(rng.integers(0, num_mi))
        d = int(rng.integers(0, num_dis))
        pair = (r, d)
        if pair not in pos_set and pair not in seen_neg:
            seen_neg.add(pair)
            neg_pairs.append(pair)
    neg_array = np.array(neg_pairs, dtype=np.int64)

    np.savetxt(os.path.join(out_dir, "MDA.edgelist"), pos_array, fmt="%d")
    np.savetxt(os.path.join(out_dir, "no_MDA.edgelist"), neg_array, fmt="%d")
    np.savetxt(os.path.join(out_dir, "mi_dis_association_asmsg.txt"), m_d, fmt="%d")

    # Attribute kNN graphs from ASMSG node features (RNA-FM 640d and Disease 128d)
    print("Computing kNN attribute graphs from ASMSG node features...")
    mi_att_graph = construct_knn_graph(cosine_similarity(rna_x), top_k=top_k)
    dis_att_graph = construct_knn_graph(cosine_similarity(dis_x), top_k=top_k)
    np.savetxt(os.path.join(out_dir, "mi_att_graph.txt"), mi_att_graph, fmt="%d")
    np.savetxt(os.path.join(out_dir, "dis_att_graph.txt"), dis_att_graph, fmt="%d")

    print(f"Saved dataset_asmsg files to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare ASMSG dataset for SSCLMD comparison")
    parser.add_argument("--graph_path", default="../asmsg/features/asmsg_hetero_graph.pt")
    parser.add_argument("--out_dir", default="dataset_asmsg")
    parser.add_argument("--num_neg", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=0)
    args, _ = parser.parse_known_args()
    prepare_asmsg_dataset(args.graph_path, args.out_dir, args.num_neg, args.seed)
