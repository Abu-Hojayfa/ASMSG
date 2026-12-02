"""Dry run + leakage self-check for the similarity ablation (ARM 2).
NEW FILE. Seed 42, regime random ONLY. No training.

Steps:
 1. Build GIP (+ seq-sim variant) features from the persisted split
    outputs/splits/seed42 via the real CLI of gip_features.py.
 2. Build the similarity graph via build_graph_similarity_v2.py's CLI;
    verify shapes, no NaN/Inf, drug.x and all edge_index identical to base.
 3. LEAKAGE SELF-CHECK (scratch copies in /tmp, real split files untouched):
    a. Perturb TEST: delete one test positive and append a fabricated one
       in the scratch copy -> recomputed features must be BIT-IDENTICAL.
    b. Perturb VAL the same way -> features must be BIT-IDENTICAL.
    c. Sensitivity: delete one TRAIN positive -> features MUST change
       (proves the computation really reads train, i.e. (a)/(b) are not
       vacuous).
    The feature module only ever opens rna_disease_train.json +
    split_meta.json of its --split-dir; (a)+(b) demonstrate that held-out
    content cannot influence the features, (c) that train content does.
 4. Evidence -> outputs/features_similarity/random_seed42/DRY_RUN_EVIDENCE.json

Run: venv/bin/python src/features_similarity/dry_run_similarity.py
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve()
V2_ROOT = HERE.parents[2]
PY = sys.executable
SPLIT_DIR = V2_ROOT / "outputs" / "splits" / "seed42"
FEAT_DIR = V2_ROOT / "outputs" / "features_similarity" / "random_seed42"
BASE_GRAPH = V2_ROOT / "outputs" / "dataset_v2" / "asmsg_hetero_graph_dataset_v2.pt"
FILES = ["rna_gip_features.npy", "disease_gip_features.npy",
         "K_rna_gip.npy", "K_disease_gip.npy"]


def run_cli(args):
    r = subprocess.run([PY] + args, cwd=V2_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"CLI failed: {args}\n{r.stdout}\n{r.stderr}")
    return r.stdout.strip()


def features_from(split_dir, out_root):
    run_cli(["src/features_similarity/gip_features.py", "--seed", "42",
             "--regime", "random", "--split-dir", str(split_dir),
             "--out-root", str(out_root)])
    d = Path(out_root) / "random_seed42"
    return {f: np.load(d / f) for f in FILES}


def perturb(split_name, scratch):
    p = scratch / f"rna_disease_{split_name}.json"
    pairs = json.loads(p.read_text())
    removed = pairs.pop(0)
    fabricated = [0, 0] if [0, 0] not in pairs else [1, 1]
    pairs.append(fabricated)
    p.write_text(json.dumps(pairs))
    return removed, fabricated


def main():
    ev = {"seed": 42, "regime": "random", "split_dir": str(SPLIT_DIR)}
    # 1) real feature build (with seq-sim variant files as well)
    ev["cli_features"] = run_cli(["src/features_similarity/gip_features.py",
                                  "--seed", "42", "--regime", "random",
                                  "--split-dir", str(SPLIT_DIR), "--with-seq-sim"])
    meta = json.loads((FEAT_DIR / "feature_meta.json").read_text())
    ev["feature_meta"] = meta
    base = {f: np.load(FEAT_DIR / f) for f in FILES}
    ev["shapes"] = {f: list(base[f].shape) for f in FILES}
    ev["finite"] = {f: bool(np.isfinite(base[f]).all()) for f in FILES}
    seq = np.load(FEAT_DIR / "rna_features_gip_seqsim.npy")
    ev["seqsim_concat_shape"] = list(seq.shape)
    ev["seqsim_finite"] = bool(np.isfinite(seq).all())

    # 2) graph build + identity checks
    ev["cli_graph"] = run_cli(["src/graph/build_graph_similarity_v2.py",
                               "--seed", "42", "--regime", "random"])
    g = torch.load(FEAT_DIR / "asmsg_hetero_graph_similarity.pt", weights_only=False)
    b = torch.load(BASE_GRAPH, weights_only=False)
    ev["graph"] = {
        "rna_x": list(g["rna"].x.shape), "disease_x": list(g["disease"].x.shape),
        "drug_x": list(g["drug"].x.shape),
        "rna_nan": bool(torch.isnan(g["rna"].x).any()),
        "disease_nan": bool(torch.isnan(g["disease"].x).any()),
        "drug_x_identical_to_base": bool(torch.equal(g["drug"].x, b["drug"].x)),
        "edges_identical_to_base": {
            "/".join(et): bool(torch.equal(g[et].edge_index, b[et].edge_index))
            for et in [("rna", "associates_with", "disease"), ("rna", "interacts_with", "drug"),
                       ("disease", "rev_associates_with", "rna"), ("drug", "rev_interacts_with", "rna")]},
        "node_counts": {t: g[t].num_nodes for t in ("rna", "drug", "disease")}}

    # 3) leakage self-check on scratch copies
    ev["leakage"] = {}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name in ("test", "val"):
            scratch = td / f"perturbed_{name}"
            shutil.copytree(SPLIT_DIR, scratch)
            removed, fabricated = perturb(name, scratch)
            pert = features_from(scratch, td / f"out_{name}")
            same = {f: bool(np.array_equal(base[f], pert[f])) for f in FILES}
            ev["leakage"][f"perturb_{name}"] = {
                "removed_pair": removed, "fabricated_pair": fabricated,
                "features_bit_identical": same, "pass": all(same.values())}
        scratch = td / "perturbed_train"
        shutil.copytree(SPLIT_DIR, scratch)
        removed, _ = perturb("train", scratch)
        # undo the fabrication: pure single-train-pair removal
        p = scratch / "rna_disease_train.json"
        pairs = json.loads(p.read_text()); pairs.pop()
        p.write_text(json.dumps(pairs))
        pert = features_from(scratch, td / "out_train")
        diff = {f: bool(not np.array_equal(base[f], pert[f])) for f in FILES}
        ev["leakage"]["remove_one_train_pair"] = {
            "removed_pair": removed, "features_changed": diff,
            "pass": all(diff[f] for f in ("rna_gip_features.npy", "disease_gip_features.npy"))}
    ev["leakage_pass"] = all(v["pass"] for v in ev["leakage"].values())
    ev["all_checks_pass"] = bool(ev["leakage_pass"] and all(ev["finite"].values())
                                 and ev["seqsim_finite"] and not ev["graph"]["rna_nan"]
                                 and not ev["graph"]["disease_nan"]
                                 and ev["graph"]["drug_x_identical_to_base"]
                                 and all(ev["graph"]["edges_identical_to_base"].values()))
    (FEAT_DIR / "DRY_RUN_EVIDENCE.json").write_text(json.dumps(ev, indent=2))
    print(json.dumps({"shapes": ev["shapes"], "graph": ev["graph"],
                      "leakage_pass": ev["leakage_pass"],
                      "all_checks_pass": ev["all_checks_pass"]}, indent=2))
    print(f"Evidence -> {FEAT_DIR / 'DRY_RUN_EVIDENCE.json'}")


if __name__ == "__main__":
    main()
