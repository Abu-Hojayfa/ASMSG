import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold

from asmsg_model import ASMSG, info_nce_loss, margin_triplet_loss


def parse_args():
    parser = argparse.ArgumentParser(description="5-Fold CV runner for ASMSG on ASMSG dataset (matching SSCLMD splits)")
    parser.add_argument("--graph_path", type=str, default="features/asmsg_hetero_graph.pt",
                        help="Path to asmsg_hetero_graph.pt")
    parser.add_argument("--edgelist_dir", type=str, default="../ssclmd/dataset_asmsg",
                        help="Directory containing MDA.edgelist and no_MDA.edgelist")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory to save fold checkpoints and results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--lambda_infonce", type=float, default=0.1)
    parser.add_argument("--lambda_triplet", type=float, default=0.05)
    parser.add_argument("--no-cuda", action="store_true", default=False)
    args, _ = parser.parse_known_args()
    return args


def load_identical_splits(edgelist_dir, seed=0, n_splits=5):
    """Use the exact same shuffle + 5-fold CV split logic as SSCLMD."""
    pos_file = os.path.join(edgelist_dir, "MDA.edgelist")
    neg_file = os.path.join(edgelist_dir, "no_MDA.edgelist")

    positive = np.loadtxt(pos_file, dtype=np.int64)
    np.random.seed(seed)
    np.random.shuffle(positive)

    negative_all = np.loadtxt(neg_file, dtype=np.int64)
    np.random.shuffle(negative_all)
    negative = np.asarray(negative_all[:positive.shape[0]])

    positive = np.concatenate([positive, np.ones((positive.shape[0], 1), dtype=np.int64)], axis=1)
    negative = np.concatenate([negative, np.zeros((negative.shape[0], 1), dtype=np.int64)], axis=1)
    all_data = np.vstack((positive, negative))

    print(f"Loaded {pos_file}: Positives={len(positive)}, Negatives={len(negative)}")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for train_idx, test_idx in kf.split(all_data):
        splits.append((all_data[train_idx], all_data[test_idx]))
    return splits


def build_fold_edge_index_dict(base_graph, train_pos_pairs, device):
    """Build heterogeneous graph edge_index_dict containing ONLY training-fold RNA-Disease edges."""
    src = torch.tensor(train_pos_pairs[:, 0], dtype=torch.long, device=device)
    dst = torch.tensor(train_pos_pairs[:, 1], dtype=torch.long, device=device)

    rd_edge = torch.stack([src, dst], dim=0)
    dr_edge = torch.stack([dst, src], dim=0)

    # Deduplicate auxiliary RNA-Drug edges cleanly
    rg_raw = base_graph["rna", "targets", "drug"].edge_index
    rg_unique = sorted(set(zip(rg_raw[0].tolist(), rg_raw[1].tolist())))
    rg_src = torch.tensor([p[0] for p in rg_unique], dtype=torch.long, device=device)
    rg_dst = torch.tensor([p[1] for p in rg_unique], dtype=torch.long, device=device)

    rg_edge = torch.stack([rg_src, rg_dst], dim=0)
    gr_edge = torch.stack([rg_dst, rg_src], dim=0)

    return {
        ("rna", "associates_with", "disease"): rd_edge,
        ("disease", "rev_associates_with", "rna"): dr_edge,
        ("rna", "targets", "drug"): rg_edge,
        ("drug", "rev_targets", "rna"): gr_edge,
    }


@torch.no_grad()
def evaluate_fold(model, x_dict, edge_index_dict, test_data, device):
    model.eval()
    z_dict = model(x_dict, edge_index_dict, create_contrastive_view=False)

    src = torch.tensor(test_data[:, 0], dtype=torch.long, device=device)
    dst = torch.tensor(test_data[:, 1], dtype=torch.long, device=device)
    labels_t = torch.tensor(test_data[:, 2], dtype=torch.float32, device=device)

    rna_emb = z_dict["rna"][src]
    dis_emb = z_dict["disease"][dst]
    preds_t = model.predict_link(rna_emb, dis_emb).view(-1)

    loss = F.binary_cross_entropy(preds_t, labels_t).item()
    preds = preds_t.cpu().numpy()
    labels = test_data[:, 2]
    binary_preds = (preds >= 0.5).astype(int)

    return (
        roc_auc_score(labels, preds),
        average_precision_score(labels, preds),
        f1_score(labels, binary_preds),
        loss,
    )


def train_fold(fold, base_graph, train_data, test_data, args, device):
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path = os.path.join(args.checkpoint_dir, f"asmsg_MDA_fold_{fold}.pth")

    x_dict = {
        "rna": base_graph["rna"].x.to(device),
        "disease": base_graph["disease"].x.to(device),
        "drug": base_graph["drug"].x.to(device),
    }

    train_pos = train_data[train_data[:, 2] == 1][:, :2]
    edge_index_dict = build_fold_edge_index_dict(base_graph, train_pos, device)

    train_src = torch.tensor(train_data[:, 0], dtype=torch.long, device=device)
    train_dst = torch.tensor(train_data[:, 1], dtype=torch.long, device=device)
    train_labels = torch.tensor(train_data[:, 2], dtype=torch.float32, device=device)

    model = ASMSG(hidden_channels=args.hidden, num_layers=args.num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0)
        print(f"Resuming Fold {fold} from epoch {start_epoch + 1} ({ckpt_path})...")

    if start_epoch >= args.epochs:
        print(f"Fold {fold} has already completed all {args.epochs} epochs.")
    else:
        t_total = time.time()
        print(f"Start Training ASMSG Fold {fold} on {device}...")

        for epoch in range(start_epoch, args.epochs):
            t0 = time.time()
            model.train()
            optimizer.zero_grad()

            z1_dict = model(x_dict, edge_index_dict, create_contrastive_view=False)
            z2_dict = model(x_dict, edge_index_dict, create_contrastive_view=True)

            contrastive_loss = 0.0
            triplet_loss = 0.0
            for node_type in ["rna", "disease", "drug"]:
                anchor = z1_dict[node_type]
                positive = z2_dict[node_type]
                perm = torch.randperm(anchor.size(0), device=device)
                negative = z1_dict[node_type][perm]
                contrastive_loss += info_nce_loss(anchor, positive)
                triplet_loss += margin_triplet_loss(anchor, positive, negative)

            rna_emb = z1_dict["rna"][train_src]
            dis_emb = z1_dict["disease"][train_dst]
            preds = model.predict_link(rna_emb, dis_emb).view(-1)
            link_loss = F.binary_cross_entropy(preds, train_labels)

            total_loss = link_loss + args.lambda_infonce * contrastive_loss + args.lambda_triplet * triplet_loss
            total_loss.backward()
            optimizer.step()

            if (epoch + 1) % 10 == 0 or epoch == start_epoch or (epoch + 1) == args.epochs:
                train_auc = roc_auc_score(train_data[:, 2], preds.detach().cpu().numpy())
                print(
                    f"epoch: {epoch + 1:04d} loss_train: {total_loss.item():.4f} "
                    f"auroc_train: {train_auc:.4f} time: {time.time() - t0:.4f}s"
                )

            if (epoch + 1) % 10 == 0 or (epoch + 1) == args.epochs:
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                }, ckpt_path)
                print(f"--> Saved checkpoint to {ckpt_path} (Fold {fold}, Epoch {epoch + 1})")

        print(f"Fold {fold} training finished in {time.time() - t_total:.2f}s")

    auroc, auprc, f1, test_loss = evaluate_fold(model, x_dict, edge_index_dict, test_data, device)
    print(f"Fold {fold} Test -> loss: {test_loss:.4f} auroc: {auroc:.4f} auprc: {auprc:.4f} f1: {f1:.4f}")
    return auroc, auprc, f1, test_loss


def main():
    args = parse_args()
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed(args.seed)
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")

    base_graph = torch.load(args.graph_path, map_location="cpu", weights_only=False)
    splits = load_identical_splits(args.edgelist_dir, seed=args.seed, n_splits=5)

    fold_metrics = []
    for fold, (train_data, test_data) in enumerate(splits, start=1):
        print(f"\n=== Fold {fold}/5 (ASMSG on dataset_asmsg - MDA) ===")
        metrics = train_fold(fold, base_graph, train_data, test_data, args, device)
        fold_metrics.append(metrics)

    aurocs = [m[0] for m in fold_metrics]
    auprcs = [m[1] for m in fold_metrics]
    f1s = [m[2] for m in fold_metrics]

    summary = (
        "\n===== 5-Fold Summary (ASMSG - dataset_asmsg MDA) =====\n"
        f"Mean AUROC: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}\n"
        f"Mean AUPRC: {np.mean(auprcs):.4f} +/- {np.std(auprcs):.4f}\n"
        f"Mean F1:    {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}\n"
    )
    print(summary)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    results_path = os.path.join(args.checkpoint_dir, "asmsg_MDA_results.txt")
    with open(results_path, "w") as f:
        for i, (auroc, prc, f1, loss) in enumerate(fold_metrics, start=1):
            f.write(f"Fold {i}: loss={loss:.4f}, auroc={auroc:.4f}, auprc={prc:.4f}, f1={f1:.4f}\n")
        f.write(summary)
    print(f"Saved summary to {results_path}")


if __name__ == "__main__":
    main()
