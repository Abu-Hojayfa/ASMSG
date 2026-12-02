"""ASMSG v2 adapter: build the HeteroData graph train.py expects, from the
verified dataset-v2 CSV package instead of the raw source files.

NEW FILE (adapter round). It does NOT modify or replace
build_hetero_graph_v2.py; it mirrors that builder's graph contract exactly:

  * node types  rna / drug / disease
  * edge types  (rna, associates_with, disease), (rna, interacts_with, drug)
    plus reverse edges (disease, rev_associates_with, rna) and
    (drug, rev_interacts_with, rna) -- actually created, as in the builder.
  * edge de-duplication to UNIQUE (source, target) pairs, first occurrence
    in source order wins (builder's dedup()).
  * disease features: seeded torch.randn, generator manual_seed(seed),
    dim from --disease-dim (default 128) -- the builder never uses sd.csv
    (headerless/label-less) and neither does this adapter; dataset-v2 ships
    no disease features at all. This is logged, not hidden.

FEATURELESS-NODE FINDING (checked against build_hetero_graph_v2.py):
  The v2 builder has NO feature fallback for RNA or drug nodes. Its node
  sets ARE the feature tables (features/rna_names_order.csv /
  drug_names_order.csv): a node exists in the graph iff it has a feature
  row. The only seeded-randn fallback in the builder is for DISEASE nodes.
  Mirroring the builder therefore means:
    - RNA nodes  = dataset-v2 RNAs with has_rnafm_feature=true
                   (feature_index >= 0): 1,094 of 29,953. The other 28,859
                   are EXCLUDED (no features exist for them) and counted.
    - Drug nodes = dataset-v2 drugs with has_chemberta_feature=true:
                   1,354 of 1,473. The other 119 are EXCLUDED and counted.
    - Disease nodes = ALL 2,483 rows of nodes_disease.csv, in FILE ORDER
                   (the task-specified order; NOT re-sorted, unlike the
                   builder which derives a sorted set from raw edge names --
                   dataset-v2 is already normalised, so its order is used).
  Feature-bearing nodes are kept even if all their edges were excluded
  (the builder likewise keeps every feature-table node, edged or not).
  The trainable (edge-bearing) population is reported separately in
  build_stats.json: 932 RNAs carry >=1 retained RNA-disease edge.

  There is NO code path here that fabricates RNA/drug features (no randn
  for feature_index=-1 rows): inventing features would not be "the
  builder's fallback", because the builder has none.

NODE ORDER in the graph:
  * rna / drug: feature-bearing nodes sorted by feature_index ascending
    (closest analogue of the builder, whose index = feature-table row).
    graph_index -> (node_id, feature_index) is saved to
    outputs/.../rna_nodes_order.csv and drug_nodes_order.csv.
  * disease: nodes_disease.csv file order; saved to disease_nodes_order.csv.

EDGE ATTRIBUTES / SIDECARS:
  HeteroData here carries edge_index only (as the builder's graph does),
  so attributes live in sidecar CSVs keyed by edge position (the column
  index in the FORWARD edge_index tensor):
    edge_attributes_rna_disease.csv -- one row per unique graph edge:
      edge_position, rna_graph_index, disease_graph_index, rna_id,
      disease_id, n_source_rows, source_edge_ids, arm_ambiguous_any,
      arm_ambiguous_all, locus_ambiguous_any, mapping_types, sources,
      pmid_list (union, ';'-joined)
    edge_attributes_rna_drug.csv -- same idea plus phenotype_effects
      (ALL distinct effects for the pair, ';'-joined -- conflicting
      resistant/sensitive pairs are preserved as both values, never
      collapsed to one) and phenotype_effect_conflict flag.
  arm_ambiguous policy: BOTH mature arms of a precursor-level association
  are separate dataset-v2 edges to DIFFERENT RNA nodes, so both survive
  as separate graph edges (when feature-bearing). Nothing is collapsed
  to a single (-5p) arm -- that was the builder's alias-table behaviour
  and dataset-v2 deliberately replaced it.

Usage:
  python src/graph/build_graph_from_dataset_v2.py \
      [--dataset-dir <dataset-v2>] [--features-dir <repo/features>] \
      [--out-dir <v2/outputs/dataset_v2>] [--seed 42] [--disease-dim 128]
Defaults resolve from this file's location inside asmsg-work.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

HERE = Path(__file__).resolve()
V2_ROOT = HERE.parents[2]            # asmsg-work/v2
ASMSG_WORK = HERE.parents[3]         # asmsg-work
HIDDEN = HERE.parents[4]             # goals/.../hidden_files
DEFAULT_DATASET_DIR = HIDDEN / "dataset-v2"
DEFAULT_FEATURES_DIR = ASMSG_WORK / "repo" / "features"
DEFAULT_OUT_DIR = V2_ROOT / "outputs" / "dataset_v2"


def as_bool(s):
    return str(s).strip().lower() in ("true", "1", "t", "yes")


def dedup_pairs(pairs):
    """Builder-identical dedup: unique pairs, first occurrence wins."""
    seen, out = set(), []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def aggregate_sidecar(df, pair_cols, graph_pairs, index_maps, kind):
    """One sidecar row per unique graph edge, keyed by edge position.

    df: the retained (feature-aligned) edge rows, with a '_pair' column of
    graph-index pairs. All source rows that collapse into one unique pair
    are listed (source_edge_ids) and their attributes aggregated without
    dropping distinctions (any/all for flags, unions for lists).
    """
    grouped = {}
    for _, row in df.iterrows():
        grouped.setdefault(row["_pair"], []).append(row)
    rows = []
    for pos, pair in enumerate(graph_pairs):
        src = grouped[pair]
        first = src[0]
        rec = {"edge_position": pos,
               "src_graph_index": pair[0], "dst_graph_index": pair[1],
               "n_source_rows": len(src),
               "source_edge_ids": ";".join(str(r["edge_id"]) for r in src),
               "arm_ambiguous_any": any(as_bool(r["arm_ambiguous"]) for r in src),
               "arm_ambiguous_all": all(as_bool(r["arm_ambiguous"]) for r in src),
               "locus_ambiguous_any": any(as_bool(r["locus_ambiguous"]) for r in src),
               "mapping_types": ";".join(sorted({str(r["mapping_type"]) for r in src})),
               "sources": ";".join(sorted({str(r["source"]) for r in src})),
               "pmid_list": ";".join(sorted({p for r in src
                                             for p in str(r["pmid_list"]).split(";") if p and p != "nan"}))}
        if kind == "rna_disease":
            rec.update({"rna_id": first["rna_id"], "disease_id": first["disease_id"],
                        "rna_name": first["rna_name"], "disease_key": first["disease_key"]})
        else:
            effects = sorted({str(r["phenotype_effect"]) for r in src
                              if str(r["phenotype_effect"]) != "nan"})
            rec.update({"rna_id": first["rna_id"], "drug_id": first["drug_id"],
                        "rna_name": first["rna_name"], "drug_name": first["drug_name"],
                        "phenotype_effects": ";".join(effects),
                        "phenotype_effect_conflict": len(effects) > 1})
        rows.append(rec)
    return rows


def build(dataset_dir: Path, features_dir: Path, out_dir: Path,
          seed: int = 42, disease_dim: int = 128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclusions = []  # (category, count, reason) -- NOTHING is dropped silently

    # ---------------- nodes ----------------
    rna_nodes = pd.read_csv(dataset_dir / "nodes_rna.csv", dtype=str)
    drug_nodes = pd.read_csv(dataset_dir / "nodes_drug.csv", dtype=str)
    disease_nodes = pd.read_csv(dataset_dir / "nodes_disease.csv", dtype=str)

    rna_feat_mask = rna_nodes["has_rnafm_feature"].map(as_bool)
    drug_feat_mask = drug_nodes["has_chemberta_feature"].map(as_bool)
    exclusions.append(("rna_nodes_without_rnafm_feature", int((~rna_feat_mask).sum()),
                       "feature_index=-1; v2 builder has no RNA feature fallback "
                       "(its node set IS the feature table) -> node excluded"))
    exclusions.append(("drug_nodes_without_chemberta_feature", int((~drug_feat_mask).sum()),
                       "feature_index=-1; v2 builder has no drug feature fallback -> node excluded"))

    # Feature-bearing nodes, ordered by feature_index (builder analogue).
    rna_kept = (rna_nodes[rna_feat_mask]
                .assign(_fi=lambda d: d["feature_index"].astype(int))
                .sort_values("_fi").reset_index(drop=True))
    drug_kept = (drug_nodes[drug_feat_mask]
                 .assign(_fi=lambda d: d["feature_index"].astype(int))
                 .sort_values("_fi").reset_index(drop=True))
    assert rna_kept["_fi"].is_unique and drug_kept["_fi"].is_unique
    rna_gidx = {rid: i for i, rid in enumerate(rna_kept["rna_id"])}
    drug_gidx = {did: i for i, did in enumerate(drug_kept["drug_id"])}
    # Disease index = nodes_disease.csv FILE ORDER (do not sort/re-derive).
    disease_gidx = {did: i for i, did in enumerate(disease_nodes["disease_id"])}

    rna_mat = np.load(features_dir / "rna_features_rnafm.npy")
    drug_mat = np.load(features_dir / "drug_features_chemberta.npy")
    assert rna_mat.shape[1] == 640 and drug_mat.shape[1] == 384
    rna_x = rna_mat[rna_kept["_fi"].to_numpy()]     # gather by feature_index
    drug_x = drug_mat[drug_kept["_fi"].to_numpy()]
    # Disease features: builder-identical seeded randn fallback (M4 logic:
    # no alignable disease features exist; dataset-v2 ships none).
    g = torch.Generator().manual_seed(seed)
    disease_x = torch.randn((len(disease_nodes), disease_dim), generator=g)
    print(f"Disease features: SEEDED randn ({len(disease_nodes)}x{disease_dim}, seed={seed}). "
          "Reason: dataset-v2 ships no disease features (mirrors v2 builder fallback).")

    # ---------------- edges ----------------
    rd = pd.read_csv(dataset_dir / "edges_rna_disease.csv", dtype=str)
    rg = pd.read_csv(dataset_dir / "edges_rna_drug.csv", dtype=str)
    rd_raw_rows, rg_raw_rows = len(rd), len(rg)
    rd_raw_unique = rd.drop_duplicates(["rna_id", "disease_id"]).shape[0]
    rg_raw_unique = rg.drop_duplicates(["rna_id", "drug_id"]).shape[0]

    rd_kept = rd[rd["rna_id"].isin(rna_gidx)].copy()
    exclusions.append(("rna_disease_edge_rows_dropped_rna_featureless",
                       int(rd_raw_rows - len(rd_kept)),
                       "edge's RNA has no RNA-FM feature -> RNA node excluded (see above)"))
    rg_rna_ok = rg["rna_id"].isin(rna_gidx)
    rg_drug_ok = rg["drug_id"].isin(drug_gidx)
    rg_kept = rg[rg_rna_ok & rg_drug_ok].copy()
    exclusions.append(("rna_drug_edge_rows_dropped_rna_featureless_only",
                       int(((~rg_rna_ok) & rg_drug_ok).sum()), "RNA featureless, drug featured"))
    exclusions.append(("rna_drug_edge_rows_dropped_drug_featureless_only",
                       int((rg_rna_ok & (~rg_drug_ok)).sum()), "drug featureless, RNA featured"))
    exclusions.append(("rna_drug_edge_rows_dropped_both_featureless",
                       int(((~rg_rna_ok) & (~rg_drug_ok)).sum()), "both endpoints featureless"))

    rd_kept["_pair"] = [(rna_gidx[r], disease_gidx[d])
                        for r, d in zip(rd_kept["rna_id"], rd_kept["disease_id"])]
    rg_kept["_pair"] = [(rna_gidx[r], drug_gidx[d])
                        for r, d in zip(rg_kept["rna_id"], rg_kept["drug_id"])]
    rd_pairs = dedup_pairs(rd_kept["_pair"].tolist())
    rg_pairs = dedup_pairs(rg_kept["_pair"].tolist())
    exclusions.append(("rna_disease_duplicate_rows_collapsed_by_builder_dedup",
                       int(len(rd_kept) - len(rd_pairs)),
                       "builder dedup() to unique pairs; collapsed rows preserved in sidecar"))
    exclusions.append(("rna_drug_duplicate_rows_collapsed_by_builder_dedup",
                       int(len(rg_kept) - len(rg_pairs)),
                       "builder dedup() to unique pairs; collapsed rows preserved in sidecar"))

    # ---------------- graph (same structure as builder) ----------------
    data = HeteroData()
    data["rna"].x = torch.tensor(np.asarray(rna_x), dtype=torch.float)
    data["drug"].x = torch.tensor(np.asarray(drug_x), dtype=torch.float)
    data["disease"].x = disease_x

    def ei(pairs):
        return (torch.tensor(list(zip(*pairs)), dtype=torch.long) if pairs
                else torch.empty((2, 0), dtype=torch.long))
    data["rna", "associates_with", "disease"].edge_index = ei(rd_pairs)
    data["rna", "interacts_with", "drug"].edge_index = ei(rg_pairs)
    data["disease", "rev_associates_with", "rna"].edge_index = ei([(d, r) for r, d in rd_pairs])
    data["drug", "rev_interacts_with", "rna"].edge_index = ei([(d, r) for r, d in rg_pairs])

    # ---------------- sidecars + node orders + stats (new files only) ----
    rd_side = aggregate_sidecar(rd_kept, ["rna_id", "disease_id"], rd_pairs, None, "rna_disease")
    rg_side = aggregate_sidecar(rg_kept, ["rna_id", "drug_id"], rg_pairs, None, "rna_drug")
    pd.DataFrame(rd_side).to_csv(out_dir / "edge_attributes_rna_disease.csv", index=False)
    pd.DataFrame(rg_side).to_csv(out_dir / "edge_attributes_rna_drug.csv", index=False)

    def write_order(df, path, id_col, name_col, extra_cols):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["graph_index", id_col, name_col] + extra_cols)
            for i, (_, r) in enumerate(df.iterrows()):
                w.writerow([i, r[id_col], r[name_col]] + [r[c] for c in extra_cols])
    write_order(rna_kept, out_dir / "rna_nodes_order.csv", "rna_id", "rna_name", ["feature_index"])
    write_order(drug_kept, out_dir / "drug_nodes_order.csv", "drug_id", "drug_name", ["feature_index"])
    write_order(disease_nodes, out_dir / "disease_nodes_order.csv",
                "disease_id", "normalised_key", ["raw_names"])

    stats = {
        "adapter": "build_graph_from_dataset_v2.py",
        "seed": seed, "disease_dim": disease_dim,
        "disease_feature_note": "seeded randn (seed=42) exactly as v2 builder; "
                                "dataset-v2 ships no disease features",
        "disease_index_order": "nodes_disease.csv file order (NOT sorted/re-derived)",
        "population_decision": "feature-aligned subgraph: builder's node set IS its "
                               "feature table (no RNA/drug feature fallback exists), "
                               "so only feature-bearing RNA/drug nodes are included; "
                               "all 2,483 disease nodes kept",
        "nodes": {"rna_total_dataset": int(len(rna_nodes)),
                  "rna_in_graph": int(len(rna_kept)),
                  "drug_total_dataset": int(len(drug_nodes)),
                  "drug_in_graph": int(len(drug_kept)),
                  "disease_total_dataset": int(len(disease_nodes)),
                  "disease_in_graph": int(len(disease_nodes))},
        "edges": {"rna_disease_rows_dataset": int(rd_raw_rows),
                  "rna_disease_unique_pairs_dataset": int(rd_raw_unique),
                  "rna_disease_rows_retained": int(len(rd_kept)),
                  "rna_disease_unique_pairs_in_graph": len(rd_pairs),
                  "rna_drug_rows_dataset": int(rg_raw_rows),
                  "rna_drug_unique_pairs_dataset": int(rg_raw_unique),
                  "rna_drug_rows_retained": int(len(rg_kept)),
                  "rna_drug_unique_pairs_in_graph": len(rg_pairs)},
        "trainable_population": {
            "rna_with_rna_disease_edge": len({p[0] for p in rd_pairs}),
            "rna_with_rna_drug_edge": len({p[0] for p in rg_pairs}),
            "rna_with_any_edge": len({p[0] for p in rd_pairs} | {p[0] for p in rg_pairs}),
            "drug_with_edge": len({p[1] for p in rg_pairs}),
            "disease_with_edge": len({p[1] for p in rd_pairs})},
        "exclusions": [{"category": c, "count": n, "reason": r} for c, n, r in exclusions],
    }
    (out_dir / "build_stats.json").write_text(json.dumps(stats, indent=2))
    torch.save(data, out_dir / "asmsg_hetero_graph_dataset_v2.pt")
    print(f"Nodes: rna={len(rna_kept)} drug={len(drug_kept)} disease={len(disease_nodes)}")
    print(f"UNIQUE edges: rna-disease={len(rd_pairs)} rna-drug={len(rg_pairs)} (+ reverse copies)")
    for c, n, _ in exclusions:
        print(f"EXCLUDED {c}: {n}")
    print(f"Saved graph -> {out_dir/'asmsg_hetero_graph_dataset_v2.pt'} ; stats -> {out_dir/'build_stats.json'}")
    print(f"Sidecars -> {out_dir/'edge_attributes_rna_disease.csv'}, {out_dir/'edge_attributes_rna_drug.csv'}")
    return data, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--disease-dim", type=int, default=128)
    a = ap.parse_args()
    build(a.dataset_dir, a.features_dir, a.out_dir, a.seed, a.disease_dim)
