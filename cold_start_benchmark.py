import argparse
import os
import sys
import numpy as np
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader
from torch_geometric.data import Data

# Add code/ and asmsg/ to Python path so we can reuse both models directly
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "ssclmd"))
sys.path.insert(0, os.path.join(ROOT_DIR, "asmsg"))

from calculating_similarity import calculate_GaussianKernel_sim, label_preprocess
from data_preprocess import Data_class
from parms_setting import settings as ssclmd_settings
from train import train_model as train_ssclmd
from utils import construct_feature_graph, construct_structure_graph, laplacian_norm, row_normalize
from train_asmsg_cv import train_fold as train_asmsg


def make_cold_start_splits(edgelist_dir, seed=42):
    """
    Create 3 strict cold-start splits (U-S, S-U, U-U) from MDA.edgelist & no_MDA.edgelist:
      - U-S: 20% RNAs are completely unseen during training
      - S-U: 20% Diseases are completely unseen during training
      - U-U: Both 20% RNAs and 20% Diseases are completely unseen during training
    """
    pos = np.loadtxt(os.path.join(edgelist_dir, "MDA.edgelist"), dtype=np.int64)
    neg_all = np.loadtxt(os.path.join(edgelist_dir, "no_MDA.edgelist"), dtype=np.int64)

    rng = np.random.RandomState(seed)
    rng.shuffle(pos)
    rng.shuffle(neg_all)
    neg = neg_all[: len(pos)]

    pos_lbl = np.concatenate([pos, np.ones((len(pos), 1), dtype=np.int64)], axis=1)
    neg_lbl = np.concatenate([neg, np.zeros((len(neg), 1), dtype=np.int64)], axis=1)
    all_pairs = np.vstack([pos_lbl, neg_lbl])

    num_rnas = int(np.loadtxt(os.path.join(edgelist_dir, "mi_dis_association_asmsg.txt")).shape[0])
    num_dis = int(np.loadtxt(os.path.join(edgelist_dir, "mi_dis_association_asmsg.txt")).shape[1])

    all_rnas = np.arange(num_rnas)
    all_dis = np.arange(num_dis)
    rng.shuffle(all_rnas)
    rng.shuffle(all_dis)

    split_r = int(0.8 * num_rnas)
    split_d = int(0.8 * num_dis)
    train_rnas = set(all_rnas[:split_r])
    test_rnas = set(all_rnas[split_r:])
    train_dis = set(all_dis[:split_d])
    test_dis = set(all_dis[split_d:])

    r_in_tr = np.array([r in train_rnas for r in all_pairs[:, 0]])
    r_in_te = np.array([r in test_rnas for r in all_pairs[:, 0]])
    d_in_tr = np.array([d in train_dis for d in all_pairs[:, 1]])
    d_in_te = np.array([d in test_dis for d in all_pairs[:, 1]])

    splits = {
        "U-S (Unseen RNA)": (all_pairs[r_in_tr], all_pairs[r_in_te], test_rnas, set()),
        "S-U (Unseen Disease)": (all_pairs[d_in_tr], all_pairs[d_in_te], set(), test_dis),
        "U-U (Dual Cold-Start)": (all_pairs[r_in_tr & d_in_tr], all_pairs[r_in_te & d_in_te], test_rnas, test_dis),
    }
    return splits, num_rnas, num_dis


def build_ssclmd_cold_data(train_data, test_data, num_mi, num_dis, edgelist_dir, args):
    """Build leakage-free SSCLMD graph (GIPK computed ONLY from train_data)."""
    train_pos = train_data[train_data[:, 2] == 1][:, :2]
    m_d = sp.coo_matrix(
        (np.ones(len(train_pos)), (train_pos[:, 0], train_pos[:, 1])),
        shape=(num_mi, num_dis),
        dtype=np.float32,
    ).toarray()

    # Recompute GIPK strictly on training edges so cold-start nodes have no leaked similarity
    theta = 0.5
    m_m_t = label_preprocess(calculate_GaussianKernel_sim(m_d), theta)
    d_d_t = label_preprocess(calculate_GaussianKernel_sim(m_d.T), theta)

    m_m_f = np.loadtxt(os.path.join(edgelist_dir, "mi_att_graph.txt"))
    d_d_f = np.loadtxt(os.path.join(edgelist_dir, "dis_att_graph.txt"))

    empty = np.zeros((0, 0), dtype=np.float64)
    l_d = np.zeros((0, num_dis), dtype=np.float32)
    l_m = np.zeros((0, num_mi), dtype=np.float32)

    s_adj = laplacian_norm(construct_structure_graph(l_d, m_d, l_m, empty, m_m_t, d_d_t))
    f_adj = laplacian_norm(construct_feature_graph(empty, m_m_f, d_d_f))

    edges_s = s_adj.nonzero()
    edges_f = f_adj.nonzero()
    edge_index_s = torch.tensor(np.vstack((edges_s[0], edges_s[1])), dtype=torch.long)
    edge_index_f = torch.tensor(np.vstack((edges_f[0], edges_f[1])), dtype=torch.long)

    total_nodes = num_mi + num_dis
    np.random.seed(args.seed)
    node_feature = row_normalize(np.random.normal(loc=0, scale=1, size=(total_nodes, args.dimensions)))
    perm_id = np.random.permutation(np.arange(total_nodes))
    x = torch.tensor(node_feature, dtype=torch.float)
    x_shuf = torch.tensor(node_feature[perm_id], dtype=torch.float)

    data_s = Data(x=x, edge_index=edge_index_s)
    data_s.num_lnc = 0
    data_s.num_dis = num_dis
    data_s.num_mi = num_mi
    data_f = Data(x=x_shuf, edge_index=edge_index_f)

    train_loader = DataLoader(Data_class(train_data), batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    test_loader = DataLoader(Data_class(test_data), batch_size=args.batch, shuffle=False, num_workers=args.workers, drop_last=False)
    return data_s, data_f, train_loader, test_loader


def filter_graph_for_cold_rnas(base_graph, hidden_rnas):
    """Remove RNA-Drug edges for unseen test RNAs so cold-start RNAs have zero graph edges."""
    if not hidden_rnas:
        return base_graph
    g = base_graph.clone()
    rg = g["rna", "targets", "drug"].edge_index
    keep_mask = torch.tensor([int(r) not in hidden_rnas for r in rg[0].tolist()], dtype=torch.bool)
    g["rna", "targets", "drug"].edge_index = rg[:, keep_mask]
    return g


def main():
    parser = argparse.ArgumentParser(description="Cold-Start (Inductive) Benchmark: ASMSG vs SSCLMD")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--checkpoint_dir", type=str, default="/kaggle/working/checkpoints/cold_start")
    args_cli, _ = parser.parse_known_args()

    edgelist_dir = os.path.join(ROOT_DIR, "ssclmd", "dataset_asmsg")
    graph_path = os.path.join(ROOT_DIR, "asmsg", "features", "asmsg_hetero_graph.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Cold-Start Benchmark on {device} (epochs={args_cli.epochs}, seed={args_cli.seed})")

    base_graph = torch.load(graph_path, map_location="cpu", weights_only=False)
    splits, num_rnas, num_dis = make_cold_start_splits(edgelist_dir, seed=args_cli.seed)

    results = []
    for idx, (name, (train_data, test_data, hidden_rnas, _)) in enumerate(splits.items(), start=1):
        tag = name.split()[0].replace("-", "")
        print(f"\n{'=' * 65}")
        print(f"Scenario {idx}/3: {name} | Train pairs={len(train_data)} | Test pairs={len(test_data)}")
        print(f"{'=' * 65}")

        # 1. Run ASMSG
        asmsg_args = argparse.Namespace(
            checkpoint_dir=os.path.join(args_cli.checkpoint_dir, f"{tag}_asmsg"),
            epochs=args_cli.epochs,
            lr=1e-3,
            weight_decay=1e-5,
            hidden=128,
            num_layers=2,
            lambda_infonce=0.1,
            lambda_triplet=0.05,
        )
        cold_graph = filter_graph_for_cold_rnas(base_graph, hidden_rnas)
        asmsg_metrics = train_asmsg(1, cold_graph, train_data, test_data, asmsg_args, device)

        # 2. Run SSCLMD
        ssclmd_args = ssclmd_settings()
        ssclmd_args.dataset = "dataset_asmsg"
        ssclmd_args.task_type = "MDA"
        ssclmd_args.loss_ratio1 = 0.1
        ssclmd_args.dimensions = 1024
        ssclmd_args.batch = args_cli.batch
        ssclmd_args.workers = args_cli.workers
        ssclmd_args.epochs = args_cli.epochs
        ssclmd_args.cuda = torch.cuda.is_available()
        ssclmd_args.checkpoint_dir = os.path.join(args_cli.checkpoint_dir, f"{tag}_ssclmd")

        data_s, data_f, tr_loader, te_loader = build_ssclmd_cold_data(
            train_data, test_data, num_rnas, num_dis, edgelist_dir, ssclmd_args
        )
        ssclmd_metrics = train_ssclmd(data_s, data_f, tr_loader, te_loader, ssclmd_args, fold=1)

        results.append((name, ssclmd_metrics, asmsg_metrics))

    # Print and save final table
    os.makedirs(args_cli.checkpoint_dir, exist_ok=True)
    summary_lines = [
        "\n===== Cold-Start Benchmark: SSCLMD vs ASMSG (dataset_asmsg) =====",
        f"{'Scenario':<25} | {'Model':<7} | {'AUROC':<8} | {'AUPRC':<8} | {'F1':<8}",
        "-" * 68,
    ]
    for name, s_m, a_m in results:
        summary_lines.append(f"{name:<25} | {'SSCLMD':<7} | {s_m[0]:.4f}   | {s_m[1]:.4f}   | {s_m[2]:.4f}")
        summary_lines.append(f"{'':<25} | {'ASMSG':<7} | {a_m[0]:.4f}   | {a_m[1]:.4f}   | {a_m[2]:.4f}")
        summary_lines.append("-" * 68)

    report = "\n".join(summary_lines)
    print(report)
    out_file = os.path.join(args_cli.checkpoint_dir, "cold_start_comparison.txt")
    with open(out_file, "w") as f:
        f.write(report + "\n")
    print(f"\nSaved cold-start comparison to {out_file}")


if __name__ == "__main__":
    main()
