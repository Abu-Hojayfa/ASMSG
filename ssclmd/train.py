import os
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.utils import to_torch_csr_tensor

from layer import SSCLMD


def _resolve_checkpoint_path(args, fold):
    """Return checkpoint path, falling back to legacy model_fold_<k>.pth for dataset1 LDA."""
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    primary = os.path.join(args.checkpoint_dir, f"{args.dataset}_{args.task_type}_fold_{fold}.pth")
    if os.path.exists(primary):
        return primary

    if args.dataset == "dataset1" and args.task_type == "LDA":
        legacy = os.path.join(args.checkpoint_dir, f"model_fold_{fold}.pth")
        if os.path.exists(legacy):
            return legacy

    return primary


def train_model(data_s, data_f, train_loader, test_loader, args, fold=1):
    checkpoint_path = _resolve_checkpoint_path(args, fold)
    save_path = os.path.join(args.checkpoint_dir, f"{args.dataset}_{args.task_type}_fold_{fold}.pth")
    device = torch.device("cuda" if args.cuda else "cpu")

    num_nodes = data_s.x.shape[0]
    num_lnc = getattr(data_s, "num_lnc", 386)
    num_dis = getattr(data_s, "num_dis", 316)

    model = SSCLMD(
        in_dim=args.dimensions,
        hid_dim=args.hidden1,
        out_dim=args.hidden2,
        decoder1=args.decoder1,
        task_type=args.task_type,
        num_lnc=num_lnc,
        num_dis=num_dis,
        dropout=args.dropout,
    ).to(device)

    data_s = data_s.to(device)
    data_f = data_f.to(device)
    # Use sparse CSR adjacency so GCNConv uses SpMM instead of materializing huge [num_edges, hidden] tensors
    data_s.adj_t = to_torch_csr_tensor(data_s.edge_index, size=(num_nodes, num_nodes))
    data_f.adj_t = to_torch_csr_tensor(data_f.edge_index, size=(num_nodes, num_nodes))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 0
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        print(f"Resuming Fold {fold} from epoch {start_epoch + 1} ({checkpoint_path})...")

    sigmoid = torch.nn.Sigmoid()
    loss_fct = torch.nn.BCEWithLogitsLoss()
    loss_node = torch.nn.BCELoss()

    lbl_1 = torch.ones(num_nodes * 2, device=device)
    lbl_2 = torch.zeros(num_nodes * 2, device=device)
    lbl = torch.cat((lbl_1, lbl_2))

    if start_epoch >= args.epochs:
        print(f"Fold {fold} has already completed all {args.epochs} epochs.")
    else:
        t_total = time.time()
        print(f"Start Training Fold {fold} on {device}...")

        for epoch in range(start_epoch, args.epochs):
            t = time.time()
            print(f"-------- Epoch {epoch + 1}/{args.epochs} --------")
            y_pred_train = []
            y_label_train = []
            loss_train = torch.tensor(0.0, device=device)

            model.train()
            for i, (label, inp) in enumerate(train_loader):
                label = label.to(device)
                optimizer.zero_grad()

                output, log = model(data_s, data_f, inp)
                log = sigmoid(log).view(-1)
                loss_class = loss_node(log, label.float())
                loss_constra = loss_fct(output, lbl)
                loss_train = loss_class + args.loss_ratio1 * loss_constra

                loss_train.backward()
                optimizer.step()

                y_label_train.extend(label.detach().cpu().numpy().flatten().tolist())
                y_pred_train.extend(log.detach().cpu().numpy().flatten().tolist())

                if i % 100 == 0:
                    print(f"epoch: {epoch + 1}/ iteration: {i + 1}/ loss_train: {loss_train.item():.6f}")

            roc_train = roc_auc_score(y_label_train, y_pred_train)
            print(f"epoch: {epoch + 1:04d} loss_train: {loss_train.item():.4f} "
                  f"auroc_train: {roc_train:.4f} time: {time.time() - t:.4f}s")

            # Save checkpoint every 10 epochs or on the final epoch
            if (epoch + 1) % 10 == 0 or (epoch + 1) == args.epochs:
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                }, save_path)
                print(f"--> Saved checkpoint to {save_path} (Fold {fold}, Epoch {epoch + 1})")

            if args.cuda:
                torch.cuda.empty_cache()

        print("Optimization Finished!")
        print(f"Total time elapsed: {time.time() - t_total:.4f}s")

    auroc_test, prc_test, f1_test, loss_test = test(model, test_loader, data_s, data_f, args, device, lbl)
    print(f"Fold {fold} Test -> loss: {loss_test:.4f} auroc: {auroc_test:.4f} "
          f"auprc: {prc_test:.4f} f1: {f1_test:.4f}")
    return auroc_test, prc_test, f1_test, loss_test


def test(model, loader, data_s, data_f, args, device, lbl):
    sigmoid = torch.nn.Sigmoid()
    loss_fct = torch.nn.BCEWithLogitsLoss()
    loss_node = torch.nn.BCELoss()

    model.eval()
    y_pred = []
    y_label = []
    total_loss = 0.0

    with torch.no_grad():
        for label, inp in loader:
            label = label.to(device)
            output, log = model(data_s, data_f, inp)
            log = sigmoid(log).view(-1)
            loss_class = loss_node(log, label.float())
            loss_constra = loss_fct(output, lbl)
            loss = loss_class + args.loss_ratio1 * loss_constra
            total_loss += loss.item()

            y_label.extend(label.detach().cpu().numpy().flatten().tolist())
            y_pred.extend(log.detach().cpu().numpy().flatten().tolist())

    outputs = (np.asarray(y_pred) >= 0.5).astype(int)
    avg_loss = total_loss / max(1, len(loader))
    return (
        roc_auc_score(y_label, y_pred),
        average_precision_score(y_label, y_pred),
        f1_score(y_label, outputs),
        avg_loss,
    )
