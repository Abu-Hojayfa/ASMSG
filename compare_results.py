import argparse
import os
import re


def parse_summary(path):
    """Extract Mean AUROC, Mean AUPRC, and Mean F1 from a *_results.txt file."""
    if not os.path.exists(path):
        return None
    text = open(path, "r", encoding="utf-8").read()
    metrics = {}
    for key in ("AUROC", "AUPRC", "F1"):
        m = re.search(rf"Mean {key}:\s+([0-9.]+)\s+\+/-\s+([0-9.]+)", text)
        if m:
            metrics[key] = f"{m.group(1)} +/- {m.group(2)}"
    return metrics if metrics else None


def main():
    parser = argparse.ArgumentParser(description="Compare ASMSG vs SSCLMD 5-fold results on dataset_asmsg")
    parser.add_argument("--asmsg_res", default="asmsg/checkpoints/asmsg_MDA_results.txt")
    parser.add_argument("--ssclmd_res", default="code/checkpoints/dataset_asmsg_MDA_results.txt")
    args, _ = parser.parse_known_args()

    asmsg_m = parse_summary(args.asmsg_res)
    ssclmd_m = parse_summary(args.ssclmd_res)

    print("\n===== ASMSG vs SSCLMD Comparison (ASMSG Main Dataset - 5-Fold CV) =====")
    print(f"{'Model':<12} | {'Mean AUROC':<20} | {'Mean AUPRC':<20} | {'Mean F1':<20}")
    print("-" * 80)
    for name, m in [("SSCLMD", ssclmd_m), ("ASMSG", asmsg_m)]:
        if m is None:
            print(f"{name:<12} | {'(not run yet)':<20} | {'(not run yet)':<20} | {'(not run yet)':<20}")
        else:
            print(f"{name:<12} | {m.get('AUROC', 'N/A'):<20} | {m.get('AUPRC', 'N/A'):<20} | {m.get('F1', 'N/A'):<20}")


if __name__ == "__main__":
    main()
