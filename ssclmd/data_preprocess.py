import os
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.model_selection import KFold
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data

from calculating_similarity import build_similarity_graphs, get_dataset_filenames
from data_preparation import build_attribute_graphs
from parms_setting import settings
from utils import construct_feature_graph, construct_structure_graph, laplacian_norm, row_normalize


class Data_class(Dataset):
    def __init__(self, triple):
        self.entity1 = triple[:, 0]
        self.entity2 = triple[:, 1]
        self.label = triple[:, 2]

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        return self.label[index], (self.entity1[index], self.entity2[index])


def _load_or_build_similarity(data_dir, dataset, alpha, theta, cache_dir):
    """Load precomputed GIPK similarity matrices or compute and cache them."""
    tag = f"{alpha}{theta}"
    if dataset == "dataset_asmsg":
        names = [f"one_hot_mi_sim_{tag}.txt", f"one_hot_dis_sim_{tag}.txt"]
        for folder in (os.path.join(data_dir, dataset), cache_dir):
            paths = [os.path.join(folder, name) for name in names]
            if all(os.path.exists(p) for p in paths):
                mi_sim, dis_sim = (np.loadtxt(p) for p in paths)
                return np.zeros((0, 0), dtype=np.float64), mi_sim, dis_sim
        print(f"Computing GIPK similarity graphs (alpha={alpha}, theta={theta}) for {dataset}...")
        return build_similarity_graphs(data_dir=data_dir, dataset=dataset, alpha=alpha, theta=theta, out_dir=cache_dir)

    names = [f"one_hot_lnc_sim_{tag}.txt", f"one_hot_mi_sim_{tag}.txt", f"one_hot_dis_sim_{tag}.txt"]

    for folder in (os.path.join(data_dir, dataset), cache_dir):
        paths = [os.path.join(folder, name) for name in names]
        if all(os.path.exists(p) for p in paths):
            return tuple(np.loadtxt(p) for p in paths)

    print(f"Computing GIPK similarity graphs (alpha={alpha}, theta={theta}) for {dataset}...")
    return build_similarity_graphs(data_dir=data_dir, dataset=dataset, alpha=alpha, theta=theta, out_dir=cache_dir)


def _load_or_build_attributes(data_dir, dataset, cache_dir):
    """Load precomputed kNN attribute graphs or compute and cache them."""
    if dataset == "dataset_asmsg":
        names = ["mi_att_graph.txt", "dis_att_graph.txt"]
        for folder in (os.path.join(data_dir, dataset), cache_dir):
            paths = [os.path.join(folder, name) for name in names]
            if all(os.path.exists(p) for p in paths):
                mi_att, dis_att = (np.loadtxt(p) for p in paths)
                return np.zeros((0, 0), dtype=np.float64), mi_att, dis_att
        raise FileNotFoundError(
            f"Missing mi_att_graph.txt / dis_att_graph.txt in {os.path.join(data_dir, dataset)}. "
            "Run prepare_asmsg_dataset.py first."
        )

    names = ["lnc_att_graph.txt", "mi_att_graph.txt", "dis_att_graph.txt"]

    for folder in (os.path.join(data_dir, dataset), cache_dir):
        paths = [os.path.join(folder, name) for name in names]
        if all(os.path.exists(p) for p in paths):
            return tuple(np.loadtxt(p) for p in paths)

    print(f"Computing k-mer kNN attribute graphs for {dataset}...")
    return build_attribute_graphs(data_dir=data_dir, dataset=dataset, out_dir=cache_dir)


def load_data(args, n_splits=5):
    """Load dataset, build per-fold topology/attribute graphs, and return 5-fold loaders."""
    dataset_path = os.path.join(args.data_dir, args.dataset)
    in_file = args.in_file or os.path.join(dataset_path, f"{args.task_type}.edgelist")
    neg_sample = args.neg_sample or os.path.join(dataset_path, f"no_{args.task_type}.edgelist")

    print(f"Loading {in_file} (dataset={args.dataset}, task={args.task_type}, seed={args.seed})...")
    positive = np.loadtxt(in_file, dtype=np.int64)

    np.random.seed(args.seed)
    np.random.shuffle(positive)

    negative_all = np.loadtxt(neg_sample, dtype=np.int64)
    np.random.shuffle(negative_all)
    negative = np.asarray(negative_all[:positive.shape[0]])
    print(f"Positive examples: {positive.shape[0]}, Negative examples: {negative.shape[0]}.")

    positive = np.concatenate([positive, np.ones((positive.shape[0], 1), dtype=np.int64)], axis=1)
    negative = np.concatenate([negative, np.zeros((negative.shape[0], 1), dtype=np.int64)], axis=1)
    all_data = np.vstack((positive, negative))

    # Load full association/interaction matrices once to know entity counts and auxiliary edges
    if args.dataset == "dataset_asmsg":
        if args.task_type != "MDA":
            raise ValueError("dataset_asmsg only contains miRNA-disease pairs; please run with --task_type MDA.")
        full_m_d = np.loadtxt(os.path.join(dataset_path, "mi_dis_association_asmsg.txt"))
        num_lnc = 0
        num_mi, num_dis = full_m_d.shape
        full_l_d = np.zeros((0, num_dis), dtype=np.float32)
        full_l_m = np.zeros((0, num_mi), dtype=np.float32)
    else:
        files = get_dataset_filenames(args.dataset)
        full_l_d = np.loadtxt(os.path.join(dataset_path, files["lnc_dis"]))
        full_m_d = np.loadtxt(os.path.join(dataset_path, files["mi_dis"]))
        full_l_m = np.loadtxt(os.path.join(dataset_path, files["lnc_mi"]))
        num_lnc, num_dis = full_l_d.shape
        num_mi = full_l_m.shape[1]

    # Task-specific similarity hyperparameters from the paper
    task_sim_params = {
        'LDA': (0.9, 0.6),
        'MDA': (0.9, 0.5),
        'LMI': (0.5, 0.5),
    }
    alpha, theta = task_sim_params[args.task_type]

    cache_dir = os.path.join(args.checkpoint_dir, "cache", args.dataset)
    l_l_t, m_m_t, d_d_t = _load_or_build_similarity(args.data_dir, args.dataset, alpha, theta, cache_dir)
    l_l_f, m_m_f, d_d_f = _load_or_build_attributes(args.data_dir, args.dataset, cache_dir)

    f_adj = laplacian_norm(construct_feature_graph(l_l_f, m_m_f, d_d_f))
    edges_f = f_adj.nonzero()
    edge_index_f = torch.tensor(np.vstack((edges_f[0], edges_f[1])), dtype=torch.long)

    # Fixed initial node features and shuffled features for contrastive learning
    total_nodes = num_lnc + num_dis + num_mi
    np.random.seed(args.seed)
    features = np.random.normal(loc=0, scale=1, size=(total_nodes, args.dimensions))
    node_feature = row_normalize(features)

    np.random.seed(args.seed)
    perm_id = np.random.permutation(np.arange(node_feature.shape[0]))
    shuf_feature = node_feature[perm_id]

    x = torch.tensor(node_feature, dtype=torch.float)
    x_shuf = torch.tensor(shuf_feature, dtype=torch.float)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
    cv_data_s, cv_data_f = [], []
    cv_train_loaders, cv_test_loaders = [], []

    train_params = {'batch_size': args.batch, 'shuffle': True, 'num_workers': args.workers, 'drop_last': True}
    test_params = {'batch_size': args.batch, 'shuffle': False, 'num_workers': args.workers, 'drop_last': False}

    for train_index, test_index in kf.split(all_data):
        train_data = all_data[train_index]
        test_data = all_data[test_index]
        train_positive = train_data[train_data[:, 2] == 1][:, :2]

        l_d, m_d, l_m = full_l_d, full_m_d, full_l_m
        if args.task_type == 'LDA':
            l_d = sp.coo_matrix((np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                                shape=(num_lnc, num_dis), dtype=np.float32).toarray()
        elif args.task_type == 'MDA':
            m_d = sp.coo_matrix((np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                                shape=(num_mi, num_dis), dtype=np.float32).toarray()
        elif args.task_type == 'LMI':
            l_m = sp.coo_matrix((np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                                shape=(num_lnc, num_mi), dtype=np.float32).toarray()

        s_adj = laplacian_norm(construct_structure_graph(l_d, m_d, l_m, l_l_t, m_m_t, d_d_t))
        edges_s = s_adj.nonzero()
        edge_index_s = torch.tensor(np.vstack((edges_s[0], edges_s[1])), dtype=torch.long)

        data_s = Data(x=x.clone(), edge_index=edge_index_s)
        data_s.num_lnc = num_lnc
        data_s.num_dis = num_dis
        data_s.num_mi = num_mi

        data_f = Data(x=x_shuf.clone(), edge_index=edge_index_f)

        cv_data_s.append(data_s)
        cv_data_f.append(data_f)
        cv_train_loaders.append(DataLoader(Data_class(train_data), **train_params))
        cv_test_loaders.append(DataLoader(Data_class(test_data), **test_params))

    print(f"Loading finished! Nodes: {total_nodes} (lnc={num_lnc}, dis={num_dis}, mi={num_mi})")
    return cv_data_s, cv_data_f, cv_train_loaders, cv_test_loaders


if __name__ == '__main__':
    args = settings()
    load_data(args)
