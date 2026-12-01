import argparse
import os
import numpy as np

"""Calculate GIPK similarities and intra-edges in the topology graph."""


def Preproces_Data(A, test_id):
    """Set positive samples from the test set to zero."""
    copy_A = A.copy()
    for i in range(test_id.shape[0]):
        copy_A[int(test_id[i][0])][int(test_id[i][1])] = 0
    return copy_A


def calculate_kernel_bandwidth(A):
    """Compute Gaussian kernel bandwidth from row norms."""
    row_norms_sq = np.sum(A ** 2, axis=1)
    mean_norm_sq = np.mean(row_norms_sq)
    return 1.0 / mean_norm_sq if mean_norm_sq > 0 else 1.0


def calculate_GaussianKernel_sim(A):
    """Compute pairwise Gaussian Interaction Profile Kernel (GIPK) similarity."""
    kernel_bandwidth = calculate_kernel_bandwidth(A)
    # Pairwise squared Euclidean distance: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    sq_norms = np.sum(A ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * np.dot(A, A.T), 0.0)
    return np.exp(-kernel_bandwidth * dist_sq)


def label_preprocess(sim_matrix, b):
    """Binarize similarity matrix using threshold b."""
    return (sim_matrix >= b).astype(np.float64)


def fuse_similarity(sim1, sim2, alpha, theta):
    """Combine two similarity matrices and apply threshold."""
    fused_sim = alpha * sim1 + (1.0 - alpha) * sim2
    return label_preprocess(fused_sim, theta)


def get_dataset_filenames(dataset):
    """Return the standard filenames for dataset1 or dataset2."""
    suffix = "2" if dataset == "dataset1" else ""
    return {
        "lnc_dis": f"lnc_dis_association_new{suffix}.txt",
        "mi_dis": f"mi_dis_association_new{suffix}.txt",
        "lnc_mi": f"lnc_mi_interaction_new{suffix}.txt",
    }


def build_similarity_graphs(data_dir=".", dataset="dataset1", alpha=0.9, theta=0.6, out_dir=None):
    """Compute (and optionally save) intra-type topology graphs for lncRNA, miRNA, and disease."""
    base_path = os.path.join(data_dir, dataset)

    if dataset == "dataset_asmsg":
        mi_dis = np.loadtxt(os.path.join(base_path, "mi_dis_association_asmsg.txt"))
        lnc_sim = np.zeros((0, 0), dtype=np.float64)
        mi_sim = label_preprocess(calculate_GaussianKernel_sim(mi_dis), theta)
        dis_sim = label_preprocess(calculate_GaussianKernel_sim(mi_dis.T), theta)

        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)
            tag = f"{alpha}{theta}"
            np.savetxt(os.path.join(out_dir, f"one_hot_mi_sim_{tag}.txt"), mi_sim)
            np.savetxt(os.path.join(out_dir, f"one_hot_dis_sim_{tag}.txt"), dis_sim)

        return lnc_sim, mi_sim, dis_sim

    files = get_dataset_filenames(dataset)
    lnc_dis = np.loadtxt(os.path.join(base_path, files["lnc_dis"]))
    mi_dis = np.loadtxt(os.path.join(base_path, files["mi_dis"]))
    lnc_mi = np.loadtxt(os.path.join(base_path, files["lnc_mi"]))

    # lncRNA GIPK similarity
    lnc_gau_1 = calculate_GaussianKernel_sim(lnc_dis)
    lnc_gau_2 = calculate_GaussianKernel_sim(lnc_mi)
    lnc_sim = fuse_similarity(lnc_gau_1, lnc_gau_2, alpha, theta)

    # miRNA GIPK similarity
    mi_gau_1 = calculate_GaussianKernel_sim(mi_dis)
    mi_gau_2 = calculate_GaussianKernel_sim(lnc_mi.T)
    mi_sim = fuse_similarity(mi_gau_1, mi_gau_2, alpha, theta)

    # disease GIPK similarity
    dis_gau_1 = calculate_GaussianKernel_sim(lnc_dis.T)
    dis_gau_2 = calculate_GaussianKernel_sim(mi_dis.T)
    dis_sim = fuse_similarity(dis_gau_1, dis_gau_2, alpha, theta)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        tag = f"{alpha}{theta}"
        np.savetxt(os.path.join(out_dir, f"one_hot_lnc_sim_{tag}.txt"), lnc_sim)
        np.savetxt(os.path.join(out_dir, f"one_hot_mi_sim_{tag}.txt"), mi_sim)
        np.savetxt(os.path.join(out_dir, f"one_hot_dis_sim_{tag}.txt"), dis_sim)

    return lnc_sim, mi_sim, dis_sim


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compute GIPK topology intra-edges")
    parser.add_argument('--dataset', default='dataset1', choices=['dataset1', 'dataset2'])
    parser.add_argument('--data_dir', default='.')
    parser.add_argument('--out_dir', default=None, help='Defaults to <data_dir>/<dataset>')
    parser.add_argument('--alpha', type=float, default=0.9, help='LDA/MDA=0.9, LMI=0.5')
    parser.add_argument('--theta', type=float, default=0.6, help='LDA=0.6, MDA/LMI=0.5')
    args, _ = parser.parse_known_args()

    save_dir = args.out_dir if args.out_dir else os.path.join(args.data_dir, args.dataset)
    lnc_sim, mi_sim, dis_sim = build_similarity_graphs(
        data_dir=args.data_dir,
        dataset=args.dataset,
        alpha=args.alpha,
        theta=args.theta,
        out_dir=save_dir,
    )
    print(f"Saved similarity matrices to {save_dir}: lnc={lnc_sim.shape}, mi={mi_sim.shape}, dis={dis_sim.shape}")
