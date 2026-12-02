"""Leakage-controlled GIP (Gaussian interaction profile) similarity features
for the ASMSG v2 FM-vs-similarity ablation (ARM 2). NEW FILE; nothing in the
existing pipeline is modified.

DESIGN (see DESIGN_SIMILARITY_ABLATION.md in this folder for the full doc):
  The ONLY information source is the TRAINING positives of ONE persisted
  split (seed + regime), read from that split's own directory
  (rna_disease_train.json, as written by evaluate.save_splits). Val/test
  files are never opened by the computation -- the leakage self-check in
  dry_run_similarity.py proves this empirically.

  A in {0,1}^{R x D}     train RNA-disease association matrix, in GRAPH
                         indices (R=1,094 RNAs, D=2,483 diseases for the
                         dataset-v2 adapter graph; taken from --n-rna /
                         --n-disease, defaulting to the base graph).
  GIP kernels (van Laarhoven et al. 2011 bandwidth normalisation):
    gamma_r = 1 / mean_i ||A_i||^2        (1.0 if the mean is 0)
    K_rna[i,j]     = exp(-gamma_r * ||A_i - A_j||^2)          (R x R)
    gamma_d = 1 / mean_j ||A_:j||^2
    K_disease[i,j] = exp(-gamma_d * ||A_:i - A_:j||^2)        (D x D)
  Features (kernel-smoothed interaction profiles):
    F_rna     = A   @ K_disease   (R x D)  RNA i represented over diseases:
                                           its train profile smoothed by
                                           disease-disease GIP similarity.
    F_disease = A.T @ K_rna       (D x R)  disease j represented over RNAs.
  Dimensions therefore are: RNA feature dim = n_diseases (2,483),
  disease feature dim = n_rnas (1,094). The raw kernels K_rna / K_disease
  are saved too, so a kernel-row variant needs no recomputation.

  Nodes with no train RNA-disease edge get an all-zero feature row. That is
  the honest leakage-controlled behaviour -- in cold_rna / cold_disease the
  held-out nodes are exactly these rows (see DESIGN doc caveat).

  DRUG SIDE: UNCHANGED. Drug features stay ChemBERTa 384-d, RNA-drug edges
  stay exactly as in the base graph. The pipeline trains (supervision) only
  on RNA-disease; RNA-drug edges enter message passing only. This module
  never reads rna_drug_*.json: the ablation changes ONE factor -- the node
  feature source for RNA and disease.

  OPTIONAL sequence similarity (--with-seq-sim): mature miRNA sequences
  from dataset-v2 mapping_precursor_mature.csv (mature_sequence column;
  fallback: repo/datasets/miRBase/mature.fa). 3-mer composition cosine
  similarity S (R x R); concatenated variant saved SEPARATELY as
  rna_features_gip_seqsim.npy = [F_rna | S] (R x (D + R)). The default
  (pure GIP) files are always written unchanged, so the headline ablation
  stays one-factor; seq-sim is a distinct, labelled variant.

OUTPUT (per seed+regime, NEVER one global file):
  outputs/features_similarity/<regime>_seed<seed>/
    rna_gip_features.npy        (R x D) float32
    disease_gip_features.npy    (D x R) float32
    K_rna_gip.npy, K_disease_gip.npy, train_assoc_matrix.npz
    [rna_seqsim.npy, rna_features_gip_seqsim.npy]   (only --with-seq-sim)
    feature_meta.json           provenance: split dir, split file sha256,
                                counts, gammas, zero-row counts, seq coverage

Usage (per seed/regime -- the split dir must be THAT split's persisted dir):
  venv/bin/python src/features_similarity/gip_features.py \
      --seed 42 --regime random \
      --split-dir outputs/splits/seed42 [--with-seq-sim]
  For grid runs, --split-dir is the grid run's own splits folder, e.g.
  outputs/grid/random_on_seed42/splits/seed42 (train_v2_ablation.py writes
  splits under its output_dir). seed/regime are validated against the
  split_meta.json inside --split-dir; a mismatch is a hard error.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve()
V2_ROOT = HERE.parents[2]
ASMSG_WORK = HERE.parents[3]
HIDDEN = HERE.parents[4]
DEFAULT_OUT_ROOT = V2_ROOT / "outputs" / "features_similarity"
DEFAULT_BASE_GRAPH = V2_ROOT / "outputs" / "dataset_v2" / "asmsg_hetero_graph_dataset_v2.pt"
DEFAULT_MAPPING = HIDDEN / "dataset-v2" / "mapping_precursor_mature.csv"
DEFAULT_MATURE_FA = ASMSG_WORK / "repo" / "datasets" / "miRBase" / "mature.fa"
DEFAULT_RNA_ORDER = V2_ROOT / "outputs" / "dataset_v2" / "rna_nodes_order.csv"


def load_train_pairs(split_dir: Path):
    """Read ONLY the training positives + meta. Val/test are never opened."""
    meta = json.loads((split_dir / "split_meta.json").read_text())
    train_path = split_dir / "rna_disease_train.json"
    pairs = [tuple(p) for p in json.loads(train_path.read_text())]
    sha = hashlib.sha256(train_path.read_bytes()).hexdigest()
    return pairs, meta, sha


def gip_kernel(profiles: np.ndarray):
    """GIP kernel over row profiles; returns (K, gamma)."""
    sq = (profiles ** 2).sum(axis=1)
    mean_sq = float(sq.mean()) if len(sq) else 0.0
    gamma = 1.0 / mean_sq if mean_sq > 0 else 1.0
    d2 = sq[:, None] + sq[None, :] - 2.0 * (profiles @ profiles.T)
    np.maximum(d2, 0.0, out=d2)
    return np.exp(-gamma * d2), gamma


def compute_features(train_pairs, n_rna, n_disease):
    A = np.zeros((n_rna, n_disease), dtype=np.float64)
    for r, d in train_pairs:
        if not (0 <= r < n_rna and 0 <= d < n_disease):
            raise ValueError(f"train pair {(r, d)} outside graph index range "
                             f"({n_rna} x {n_disease}) -- split/graph mismatch")
        A[r, d] = 1.0
    K_rna, gamma_r = gip_kernel(A)
    K_dis, gamma_d = gip_kernel(A.T)
    F_rna = (A @ K_dis).astype(np.float32)        # R x D
    F_dis = (A.T @ K_rna).astype(np.float32)      # D x R
    meta = {"gamma_rna": gamma_r, "gamma_disease": gamma_d,
            "n_train_pairs": int(A.sum()),
            "rna_zero_rows": int((A.sum(axis=1) == 0).sum()),
            "disease_zero_rows": int((A.sum(axis=0) == 0).sum())}
    return A, K_rna, K_dis, F_rna, F_dis, meta


def seq_similarity(rna_order_csv=DEFAULT_RNA_ORDER, mapping_csv=DEFAULT_MAPPING,
                   mature_fa=DEFAULT_MATURE_FA, k=3):
    """3-mer composition cosine similarity over mature miRNA sequences.

    Returns (S float32 (R x R), coverage dict). RNAs with no retrievable
    sequence get an all-zero row/column and are named in the coverage dict.
    """
    import csv as _csv
    names = []
    with open(rna_order_csv) as f:
        for row in _csv.DictReader(f):
            names.append(row["rna_name"])
    seq_by_name = {}
    with open(mapping_csv) as f:
        for row in _csv.DictReader(f):
            if row.get("mature_name") and row.get("mature_sequence"):
                seq_by_name[row["mature_name"]] = row["mature_sequence"].strip().upper()
    missing = [n for n in names if n not in seq_by_name]
    if missing and Path(mature_fa).exists():  # fallback: parse mature.fa
        cur, buf = None, []
        for line in Path(mature_fa).read_text().splitlines():
            if line.startswith(">"):
                if cur: seq_by_name.setdefault(cur, "".join(buf).upper())
                cur, buf = line[1:].split()[0], []
            else:
                buf.append(line.strip())
        if cur: seq_by_name.setdefault(cur, "".join(buf).upper())
        missing = [n for n in names if n not in seq_by_name]
    kmers = {}
    def comp(seq):
        v = np.zeros(4 ** k)
        idx = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}
        for i in range(len(seq) - k + 1):
            tri = seq[i:i + k]
            if all(c in idx for c in tri):
                code = 0
                for c in tri: code = code * 4 + idx[c]
                v[code] += 1
        n = v.sum()
        return v / n if n else v
    X = np.stack([comp(seq_by_name[n]) if n in seq_by_name else np.zeros(4 ** k)
                  for n in names])
    norms = np.linalg.norm(X, axis=1, keepdims=True); norms[norms == 0] = 1.0
    S = ((X / norms) @ (X / norms).T).astype(np.float32)
    cov = {"n_rna": len(names), "n_with_sequence": len(names) - len(missing),
           "missing_rna_names": missing, "k": k,
           "source": "dataset-v2 mapping_precursor_mature.csv mature_sequence "
                     "(fallback repo/datasets/miRBase/mature.fa)"}
    return S, cov


def build(seed, regime, split_dir, out_root=DEFAULT_OUT_ROOT,
          n_rna=None, n_disease=None, with_seq_sim=False):
    pairs, meta, sha = load_train_pairs(split_dir)
    if int(meta["seed"]) != int(seed) or str(meta["regime"]) != str(regime):
        raise ValueError(f"split_meta mismatch: dir holds seed={meta['seed']} "
                         f"regime={meta['regime']}, asked seed={seed} regime={regime}")
    if n_rna is None or n_disease is None:
        import torch
        g = torch.load(DEFAULT_BASE_GRAPH, weights_only=False)
        n_rna = n_rna or g["rna"].num_nodes
        n_disease = n_disease or g["disease"].num_nodes
    A, K_r, K_d, F_r, F_d, fmeta = compute_features(pairs, n_rna, n_disease)
    out = Path(out_root) / f"{regime}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rna_gip_features.npy", F_r)
    np.save(out / "disease_gip_features.npy", F_d)
    np.save(out / "K_rna_gip.npy", K_r.astype(np.float32))
    np.save(out / "K_disease_gip.npy", K_d.astype(np.float32))
    np.savez_compressed(out / "train_assoc_matrix.npz", A=A.astype(np.int8))
    full = {"seed": seed, "regime": regime, "split_dir": str(split_dir),
            "train_file_sha256": sha, "n_rna": n_rna, "n_disease": n_disease,
            "rna_feature_shape": list(F_r.shape), "disease_feature_shape": list(F_d.shape),
            "drug_features": "UNCHANGED ChemBERTa 384-d (not computed here)",
            "seq_similarity": None, **fmeta}
    if with_seq_sim:
        S, cov = seq_similarity()
        assert S.shape == (n_rna, n_rna)
        np.save(out / "rna_seqsim.npy", S)
        np.save(out / "rna_features_gip_seqsim.npy",
                np.concatenate([F_r, S], axis=1).astype(np.float32))
        full["seq_similarity"] = cov
        full["rna_feature_shape_gip_seqsim"] = [n_rna, F_r.shape[1] + n_rna]
    (out / "feature_meta.json").write_text(json.dumps(full, indent=2))
    print(f"[{regime} seed={seed}] train pairs={fmeta['n_train_pairs']} "
          f"F_rna={F_r.shape} F_disease={F_d.shape} "
          f"gamma_r={fmeta['gamma_rna']:.5f} gamma_d={fmeta['gamma_disease']:.5f} "
          f"zero rows rna={fmeta['rna_zero_rows']} disease={fmeta['disease_zero_rows']} "
          f"-> {out}")
    return out, full


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--regime", required=True,
                    choices=["random", "cold_rna", "cold_disease"])
    ap.add_argument("--split-dir", type=Path, default=None,
                    help="persisted split dir for THIS seed+regime "
                         "(default: outputs/splits/seed<seed>)")
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument("--n-rna", type=int, default=None)
    ap.add_argument("--n-disease", type=int, default=None)
    ap.add_argument("--with-seq-sim", action="store_true")
    a = ap.parse_args()
    sd = a.split_dir or (V2_ROOT / "outputs" / "splits" / f"seed{a.seed}")
    build(a.seed, a.regime, sd, a.out_root, a.n_rna, a.n_disease, a.with_seq_sim)
