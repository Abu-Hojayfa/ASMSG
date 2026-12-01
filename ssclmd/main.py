import os
import numpy as np
import torch

from data_preprocess import load_data
from parms_setting import settings
from train import train_model


def main():
    args = settings()
    args.cuda = not args.no_cuda and torch.cuda.is_available()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")

    data_s_list, data_f_list, train_loaders, test_loaders = load_data(args, n_splits=5)

    fold_metrics = []
    for fold, (data_s, data_f, train_loader, test_loader) in enumerate(
        zip(data_s_list, data_f_list, train_loaders, test_loaders), start=1
    ):
        print(f"\n=== Fold {fold}/5 ({args.dataset} - {args.task_type}) ===")
        metrics = train_model(data_s, data_f, train_loader, test_loader, args, fold=fold)
        fold_metrics.append(metrics)

    aurocs = [m[0] for m in fold_metrics]
    auprcs = [m[1] for m in fold_metrics]
    f1s = [m[2] for m in fold_metrics]

    summary = (
        f"\n===== 5-Fold Summary ({args.dataset} - {args.task_type}) =====\n"
        f"Mean AUROC: {np.mean(aurocs):.4f} +/- {np.std(aurocs):.4f}\n"
        f"Mean AUPRC: {np.mean(auprcs):.4f} +/- {np.std(auprcs):.4f}\n"
        f"Mean F1:    {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}\n"
    )
    print(summary)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    results_path = os.path.join(args.checkpoint_dir, f"{args.dataset}_{args.task_type}_results.txt")
    with open(results_path, "w") as f:
        for i, (auroc, prc, f1, loss) in enumerate(fold_metrics, start=1):
            f.write(f"Fold {i}: loss={loss:.4f}, auroc={auroc:.4f}, auprc={prc:.4f}, f1={f1:.4f}\n")
        f.write(summary)
    print(f"Saved summary to {results_path}")


if __name__ == '__main__':
    main()
