import argparse

# Hyperparameters and path settings (works in terminal and Kaggle/Jupyter notebooks)


def settings():
    parser = argparse.ArgumentParser(description="SSCLMD training settings")

    # Data and Kaggle paths
    parser.add_argument('--dataset', type=str, default="dataset1",
                        choices=['dataset1', 'dataset2', 'dataset_asmsg'],
                        help='Dataset folder name (dataset1, dataset2, or dataset_asmsg). Default is dataset1.')

    parser.add_argument('--data_dir', type=str, default=".",
                        help='Base directory containing dataset1/ and dataset2/ (e.g. /kaggle/input/ssclmd/code).')

    parser.add_argument('--checkpoint_dir', type=str, default="checkpoints",
                        help='Writable directory to save checkpoints and results (e.g. /kaggle/working/checkpoints).')

    parser.add_argument('--in_file', type=str, default=None,
                        help='Optional custom path to positive edgelist. Auto-selected from dataset & task_type if omitted.')

    parser.add_argument('--neg_sample', type=str, default=None,
                        help='Optional custom path to negative edgelist. Auto-selected from dataset & task_type if omitted.')

    parser.add_argument('--task_type', type=str, default="LDA", choices=['LDA', 'MDA', 'LMI'],
                        help='Prediction task type: LDA, MDA, or LMI. Default is LDA.')

    # General settings
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed. Default is 0.')

    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disables CUDA training.')

    parser.add_argument('--workers', type=int, default=0,
                        help='Number of DataLoader workers. Default is 0.')

    # Training settings
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Initial learning rate. Default is 5e-4.')

    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate. Default is 0.5.')

    parser.add_argument('--weight_decay', type=float, default=5e-4,
                        help='Weight decay (L2 loss on parameters). Default is 5e-4.')

    parser.add_argument('--batch', type=int, default=25,
                        help='Batch size. Default is 25.')

    parser.add_argument('--epochs', type=int, default=80,
                        help='Number of epochs to train. Default is 80.')

    parser.add_argument('--loss_ratio1', type=float, default=0.1,
                        help='Ratio of self-supervision loss. Default is 0.1 (paper uses 1 for LDA, 0.1 for MDA/LMI).')

    # Model parameter settings
    parser.add_argument('--dimensions', type=int, default=512,
                        help='Input node feature dimension d. Default is 512 (paper uses 512 for LDA, 1024 for MDA/LMI).')

    parser.add_argument('--hidden1', type=int, default=256,
                        help='Embedding dimension of encoder layer 1. Default is 256.')

    parser.add_argument('--hidden2', type=int, default=128,
                        help='Embedding dimension of encoder layer 2. Default is 128.')

    parser.add_argument('--decoder1', type=int, default=512,
                        help='Embedding dimension of decoder layer 1. Default is 512.')

    # parse_known_args prevents crashes in Jupyter / Kaggle notebooks
    args, _ = parser.parse_known_args()
    return args
