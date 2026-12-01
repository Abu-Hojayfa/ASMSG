import argparse
import os
import pandas as pd
import numpy as np

"""Compute k-mer sequence features and construct kNN attribute graphs."""


def k_mer(seq):
    """Compute normalized 1-mer, 2-mer, and 3-mer frequencies (84 features total)."""
    seq = str(seq).upper().replace('U', 'T')
    length = len(seq)

    def get_1mer():
        return [seq.count(base) / length for base in "ATCG"]

    def get_kmer(k):
        bases = "ATCG"
        if k == 2:
            keys = [x + y for x in bases for y in bases]
        else:
            keys = [x + y + z for x in bases for y in bases for z in bases]
        counts = {key: 0 for key in keys}
        # Match original sliding window behavior: i + k < len(seq)
        for i in range(max(0, length - k)):
            sub = seq[i:i + k]
            if sub in counts:
                counts[sub] += 1
        return [counts[key] / length for key in keys]

    return get_1mer() + get_kmer(2) + get_kmer(3)


def cosine_similarity(features):
    """Compute pairwise cosine similarity matrix for feature rows."""
    features = np.asarray(features, dtype=np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = features / norms
    return np.dot(normed, normed.T)


def construct_knn_graph(sim_matrix, top_k=22):
    """Build symmetric binary kNN adjacency matrix without self-loops."""
    num_nodes = sim_matrix.shape[0]
    knn_matrix = np.zeros((num_nodes, num_nodes), dtype=np.int64)

    for i in range(num_nodes):
        sorted_indices = np.argsort(-sim_matrix[i, :])[:top_k]
        knn_matrix[i, sorted_indices] = 1
        knn_matrix[sorted_indices, i] = 1

    np.fill_diagonal(knn_matrix, 0)
    return knn_matrix


def build_attribute_graphs(data_dir=".", dataset="dataset1", out_dir=None, top_k=22):
    """Compute kNN attribute graphs for lncRNA, miRNA, and disease."""
    suffix = "2" if dataset == "dataset1" else ""
    base_path = os.path.join(data_dir, dataset)

    lnc_df = pd.read_excel(os.path.join(base_path, f"lncRNA_sequences{suffix}.xlsx"),
                           usecols=['lncRNA_name', 'sequence'])
    lnc_features = np.array([k_mer(seq) for seq in lnc_df['sequence']])
    lnc_att_graph = construct_knn_graph(cosine_similarity(lnc_features), top_k=top_k)

    mi_df = pd.read_excel(os.path.join(base_path, f"miRNA_sequences{suffix}.xlsx"),
                          usecols=['miRNA_name', 'Sequence'])
    mi_features = np.array([k_mer(seq) for seq in mi_df['Sequence']])
    mi_att_graph = construct_knn_graph(cosine_similarity(mi_features), top_k=top_k)

    dis_sim_matrix = np.loadtxt(os.path.join(base_path, "dis_sem_sim.txt"))
    dis_att_graph = construct_knn_graph(dis_sim_matrix, top_k=top_k)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        np.savetxt(os.path.join(out_dir, "lncRNA_mer_feature.txt"), lnc_features)
        np.savetxt(os.path.join(out_dir, "miRNA_mer_feature.txt"), mi_features)
        np.savetxt(os.path.join(out_dir, "lnc_att_graph.txt"), lnc_att_graph, fmt="%d")
        np.savetxt(os.path.join(out_dir, "mi_att_graph.txt"), mi_att_graph, fmt="%d")
        np.savetxt(os.path.join(out_dir, "dis_att_graph.txt"), dis_att_graph, fmt="%d")

    return lnc_att_graph, mi_att_graph, dis_att_graph


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Build k-mer features and kNN attribute graphs")
    parser.add_argument('--dataset', default='dataset1', choices=['dataset1', 'dataset2'])
    parser.add_argument('--data_dir', default='.')
    parser.add_argument('--out_dir', default=None, help='Defaults to <data_dir>/<dataset>')
    parser.add_argument('--top_k', type=int, default=22)
    args, _ = parser.parse_known_args()

    save_dir = args.out_dir if args.out_dir else os.path.join(args.data_dir, args.dataset)
    lnc_att, mi_att, dis_att = build_attribute_graphs(
        data_dir=args.data_dir,
        dataset=args.dataset,
        out_dir=save_dir,
        top_k=args.top_k,
    )
    print(f"Saved attribute graphs to {save_dir}: lnc={lnc_att.shape}, mi={mi_att.shape}, dis={dis_att.shape}")
