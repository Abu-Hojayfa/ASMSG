#!/usr/bin/env python3
"""
ASMSG dataset v2 builder (dataset-v2 package).

Builds a clean, versioned ncRNA-disease / ncRNA-drug dataset from the
ASMSG GitHub clone, fixing the core defect of the original build:
association sources use PRECURSOR miRNA names (e.g. hsa-mir-21) while the
RNA-FM feature table uses MATURE names (e.g. hsa-miR-21-5p). The original
fuzzy prefix matcher produced the inflated 46,722 figure with false /
wrong-arm edges; exact matching left only 6 RNAs with disease edges.

This builder maps precursors -> mature products through miRBase
(hsa.gff3 `Derives_from` + mature.fa accessions). HMDD associations are
precursor-level evidence, so the PRIMARY release expands each precursor
association to BOTH mature arms as separate edges flagged
arm_ambiguous=true. No arm is ever silently chosen. A guide-arm-only
comparison is reported in stats (see DATA_CARD.md): miRBase (the only
annotation source at hand) does not annotate a dominant/guide arm, so
the only non-guessed "unambiguous" subset is precursors with exactly
one mature product.

Usage (from anywhere; paths are relative to this file / --repo):
    python build_dataset.py --repo <path-to-asmsg-clone> --out <path-to-dataset-v2>

Defaults: --repo = ../asmsg-work/repo relative to this file,
          --out  = this file's directory.
Seeded (SEED=42); no hardcoded absolute paths; no .pt/pickle is loaded.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# LncRNADisease version: UNVERIFIED. The ASMSG repo docs
# (datasets/README.md, datasets/Dataset_Details.md) call the source
# "LncRNADisease v2.0"; the shipped website_alldata.tsv carries no
# version string, and its column structure (incl. Causality /
# Clinical Application) is consistent with v3.0. Neither version is
# asserted anywhere in this package; this honest label is used as
# the source name in every output file.
LNC_SOURCE_LABEL = ("LncRNADisease (version unverified: repo docs say v2.0; "
                    "file structure consistent with v3.0)")

# miRNA-style names carry a species prefix before the first '-'
# (hsa-, mmu-, rno-, ebv-, hsv1-, ...). Any such prefix other than
# 'hsa' marks a NON-HUMAN (or viral / unverified 'novel') miRNA.
MIRNA_PREFIX_RE = re.compile(r"^([a-z]+\d*)-(miR|mir|let)-")


def mirna_species_prefix(name: str) -> str | None:
    m = MIRNA_PREFIX_RE.match(str(name))
    return m.group(1) if m else None


def is_nonhuman_rna(name: str) -> bool:
    p = mirna_species_prefix(name)
    return p is not None and p != "hsa"

SALT_SUFFIXES = [
    "mesylate", "hydrochloride", "hydrobromide", "sulfate", "sulphate",
    "phosphate", "sodium", "potassium", "calcium", "maleate", "fumarate",
    "tartrate", "besylate", "tosylate", "acetate", "citrate", "nitrate",
    "hydrate", "dihydrate", "monohydrate", "hcl", "hbr",
]


def norm_disease_key(raw: str) -> str:
    """Normalised disease key: lowercase, punctuation canonicalised."""
    s = str(raw).strip().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"['\u2019]", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def squeezed(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", key)


def parse_gff3(path: Path):
    """Return precursor and mature records from miRBase hsa.gff3."""
    precursors = {}  # MI accession -> dict
    matures = {}     # MIMAT accession -> dict (first occurrence)
    mature_by_precursor = defaultdict(list)  # MI accession -> [mature dict]
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 9:
            continue
        chrom, _src, ftype, start, end, _score, strand, _phase, attrs = f[:9]
        kv = {}
        for part in attrs.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k.strip()] = v.strip()
        if ftype == "miRNA_primary_transcript":
            precursors[kv.get("ID", "")] = {
                "accession": kv.get("ID", ""), "name": kv.get("Name", ""),
                "chrom": chrom, "start": int(start), "end": int(end), "strand": strand,
            }
        elif ftype == "miRNA":
            rec = {
                "accession": kv.get("ID", ""), "name": kv.get("Name", ""),
                "derives_from": kv.get("Derives_from", ""),
                "chrom": chrom, "start": int(start), "end": int(end), "strand": strand,
            }
            matures.setdefault(rec["accession"], rec)
            mature_by_precursor[rec["derives_from"]].append(rec)
    return precursors, matures, mature_by_precursor


def parse_mature_fa(path: Path):
    """name -> (accession, sequence) for every mature.fa header."""
    out = {}
    name = acc = None
    seq_parts: list[str] = []
    def flush():
        if name:
            out[name] = (acc, "".join(seq_parts))
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            flush()
            parts = line[1:].split()
            name = parts[0] if parts else ""
            acc = parts[1] if len(parts) > 1 else ""
            seq_parts = []
        else:
            seq_parts.append(line.strip())
    flush()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--repo", type=Path,
                    default=here.parent / "asmsg-work" / "repo",
                    help="ASMSG clone used as data source")
    ap.add_argument("--out", type=Path, default=here, help="output package dir")
    args = ap.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    _ = rng  # seeded RNG reserved for any sampling; build itself is deterministic
    stats: dict = {"seed": SEED}

    # ---------------------------------------------------------------- miRBase
    precursors, matures, mature_by_prec = parse_gff3(repo / "datasets/miRBase/hsa.gff3")
    mature_fa = parse_mature_fa(repo / "datasets/miRBase/mature.fa")
    hsa_fa = {k: v for k, v in mature_fa.items() if k.startswith("hsa-")}

    # precursor NAME (lowercased) -> sorted mature names/accessions.
    # Several precursor loci (e.g. hsa-mir-let-7a-1/-2/-3 style copies and
    # hsa-let-7a-1) can yield the same mature accession; dedupe by accession.
    name_to_matures: dict[str, dict[str, dict]] = defaultdict(dict)
    prec_rows = []
    for mi_acc, prec in precursors.items():
        mats = mature_by_prec.get(mi_acc, [])
        seen = {}
        for m in mats:
            seen[m["accession"]] = m
        for acc, m in seen.items():
            name_to_matures[prec["name"].lower()][acc] = m
        prec_rows.append({
            "precursor_name": prec["name"], "precursor_accession": mi_acc,
            "n_mature_products": len(seen),
            "mature_names": ";".join(sorted(m["name"] for m in seen.values())),
            "mature_accessions": ";".join(sorted(seen.keys())),
            "chrom": prec["chrom"], "start": prec["start"], "end": prec["end"],
            "strand": prec["strand"],
        })
    mapping_rows = []
    for prec in sorted(precursors.values(), key=lambda p: p["name"].lower()):
        key = prec["name"].lower()
        mats = sorted(name_to_matures[key].values(), key=lambda m: m["name"])
        n = len(mats)
        for m in mats:
            arm = ""
            if m["name"].endswith("-5p"):
                arm = "5p"
            elif m["name"].endswith("-3p"):
                arm = "3p"
            fa = hsa_fa.get(m["name"])
            mapping_rows.append({
                "precursor_name": prec["name"],
                "precursor_accession": prec["accession"],
                "mature_name": m["name"],
                "mature_accession": m["accession"],
                "arm": arm,
                "n_mature_products_from_precursor": n,
                "arm_ambiguous": bool(n > 1),
                "guide_arm_evidence": "",
                "in_mature_fa": bool(fa),
                "mature_sequence": fa[1] if fa else "",
                "gff3_chrom": m["chrom"], "gff3_start": m["start"],
                "gff3_end": m["end"], "gff3_strand": m["strand"],
            })
    # Family-level index: HMDD also uses unsuffixed family names
    # (hsa-mir-1, hsa-let-7a, hsa-mir-125b) whose miRBase loci carry
    # numeric suffixes (hsa-mir-1-1, hsa-mir-1-2). A family name maps to
    # the UNION of mature products (deduped by accession) across its
    # numbered loci, flagged locus_ambiguous. Letter-suffix renames
    # (e.g. hsa-mir-101a) are NOT guessed and stay unmapped.
    family_to_matures: dict[str, dict[str, dict]] = defaultdict(dict)
    family_to_loci: dict[str, list[str]] = defaultdict(list)
    for prec_name, mats in name_to_matures.items():
        # Genuine family stem ONLY: a trailing -<digits> is a LOCUS
        # number only when what remains still contains a digit, i.e.
        # the family identifier itself is numbered (hsa-mir-1-1/-2 ->
        # hsa-mir-1; hsa-mir-125b-1/-2 -> hsa-mir-125b; hsa-let-7a-1
        # -> hsa-let-7a). Stripping -<digits> from a plain numbered
        # precursor (hsa-mir-21, hsa-mir-100) would collapse it into
        # the bogus pseudo-precursor 'hsa-mir' (the pre-fix bug, which
        # fabricated 2,088 mapping rows); such names yield NO stem.
        m_stem = re.match(r"^(.*)-\d+$", prec_name)
        if m_stem and re.search(r"\d", m_stem.group(1)):
            stem = m_stem.group(1)
            family_to_loci[stem].append(prec_name)
            for acc, m in mats.items():
                family_to_matures[stem][acc] = m
    stats_family = {
        "family_names_with_numbered_loci": int(len(family_to_matures)),
        "family_stems_new_not_real_precursors": int(
            sum(1 for s in family_to_matures if s not in name_to_matures)),
    }
    for stem in sorted(family_to_matures):
        if stem in name_to_matures:
            continue  # stem is itself a real precursor name; no family row needed
        mats = sorted(family_to_matures[stem].values(), key=lambda m: m["name"])
        for m in mats:
            arm = "5p" if m["name"].endswith("-5p") else "3p" if m["name"].endswith("-3p") else ""
            fa = hsa_fa.get(m["name"])
            mapping_rows.append({
                "precursor_name": stem,
                "precursor_accession": "family_of:" + ";".join(sorted(family_to_loci[stem])),
                "mature_name": m["name"], "mature_accession": m["accession"],
                "arm": arm, "n_mature_products_from_precursor": len(mats),
                "arm_ambiguous": bool(len(mats) > 1), "guide_arm_evidence": "",
                "in_mature_fa": bool(fa), "mature_sequence": fa[1] if fa else "",
                "gff3_chrom": m["chrom"], "gff3_start": m["start"],
                "gff3_end": m["end"], "gff3_strand": m["strand"],
            })

    mapping = pd.DataFrame(mapping_rows)
    stats["mirbase"] = {
        "precursor_loci_in_gff3": int(len(precursors)),
        "unique_precursor_names": int(mapping["precursor_name"].nunique()),
        "mature_accessions_hsa_gff3": int(len(matures)),
        "mature_entries_hsa_in_mature_fa": int(len(hsa_fa)),
        "precursors_with_2plus_matures": int(
            mapping.groupby("precursor_name")["n_mature_products_from_precursor"].first().gt(1).sum()),
        "precursors_with_single_mature": int(
            mapping.groupby("precursor_name")["n_mature_products_from_precursor"].first().eq(1).sum()),
    }
    # Guide-arm note: neither hsa.gff3 nor mature.fa annotates a dominant
    # (guide) arm. We therefore do NOT guess one. The only evidence-based
    # unambiguous subset = single-product precursors (arm_ambiguous=false).

    # ------------------------------------------------------------- features
    rna_feat_names = pd.read_csv(repo / "features/rna_names_order.csv")["RNA_Name"].astype(str).tolist()
    drug_feat_names = pd.read_csv(repo / "features/drug_names_order.csv")["Drug_Name"].astype(str).tolist()
    rna_feat_idx = {n: i for i, n in enumerate(rna_feat_names)}
    drug_feat_idx = {n: i for i, n in enumerate(drug_feat_names)}
    arr_rna = np.load(repo / "features/rna_features_rnafm.npy", mmap_mode="r")
    arr_drug = np.load(repo / "features/drug_features_chemberta.npy", mmap_mode="r")
    stats["features"] = {
        "rna_features_shape": list(arr_rna.shape), "rna_names": len(rna_feat_names),
        "drug_features_shape": list(arr_drug.shape), "drug_names": len(drug_feat_names),
    }

    exclusions: list[dict] = []
    reviews_disease: list[dict] = []

    # ----------------------------------------------------------------- HMDD
    hmdd = pd.read_excel(repo / "datasets/hmdd/alldata_v4.xlsx")
    stats["hmdd_rows_raw"] = int(len(hmdd))
    hmdd["miRNA"] = hmdd["miRNA"].astype(str).str.strip()
    hmdd["disease_raw"] = hmdd["disease"].astype(str).str.strip()
    hmdd_species_prefix = hmdd["miRNA"].str.split("-").str[0]
    non_hsa_hmdd = hmdd[hmdd_species_prefix != "hsa"]
    for name, cnt in non_hsa_hmdd.groupby("miRNA").size().items():
        if name in ("14q32 cluster", "C19MC cluster"):
            # These are HUMAN miRNA clusters, not non-human entries:
            # excluded because a cluster name is not an individual
            # miRNA locus, not because of species.
            reason = ("human miRNA cluster name (cluster membership: not an "
                      "individual miRNA locus; excluded from locus-level edges)")
        else:
            reason = "non-human miRNA prefix (not hsa)"
        exclusions.append({"entity": name, "entity_type": "rna", "source": "HMDD v4.0",
                             "n_rows": int(cnt), "reason": reason})
    hmdd = hmdd[hmdd_species_prefix == "hsa"].copy()
    stats["hmdd_rows_human"] = int(len(hmdd))
    stats["hmdd_unique_precursors"] = int(hmdd["miRNA"].nunique())
    stats["hmdd_unique_diseases_raw"] = int(hmdd["disease_raw"].nunique())

    # ------------------------------------------------------- LncRNADisease
    lnc = pd.read_csv(repo / "datasets/lncrnadisease/website_alldata.tsv",
                      sep="\t", low_memory=False)
    stats["lncrnadisease_rows_raw"] = int(len(lnc))
    lnc_h = lnc[lnc["Species"] == "Homo sapiens"].copy()
    non_h = lnc[lnc["Species"] != "Homo sapiens"]
    for (sym, sp), cnt in non_h.groupby(["ncRNA Symbol", "Species"]).size().items():
        exclusions.append({"entity": str(sym), "entity_type": "rna", "source": LNC_SOURCE_LABEL,
                           "n_rows": int(cnt), "reason": f"non-human species: {sp}"})
    stats["lncrnadisease_rows_human"] = int(len(lnc_h))
    stats["lncrnadisease_unique_rna_human"] = int(lnc_h["ncRNA Symbol"].nunique())
    stats["lncrnadisease_unique_diseases_raw"] = int(lnc_h["Disease Name"].nunique())
    stats["lncrnadisease_categories_human"] = {
        str(k): int(v) for k, v in lnc_h["ncRNA Category"].value_counts().items()}

    # ------------------------------------------------------------ ncRNADrug
    dr = pd.read_excel(repo / "datasets/ncrnadrug/DR_Curated.xlsx")
    stats["ncrnadrug_rows_raw"] = int(len(dr))
    dr_h = dr[dr["Species"] == "Homo sapiens"].copy()
    non_h_dr = dr[dr["Species"] != "Homo sapiens"]
    for (sym, sp), cnt in non_h_dr.groupby(["ncRNA_Name", "Species"]).size().items():
        exclusions.append({"entity": str(sym), "entity_type": "rna", "source": "ncRNADrug DR_Curated",
                           "n_rows": int(cnt), "reason": f"non-human species: {sp}"})
    stats["ncrnadrug_rows_human"] = int(len(dr_h))
    stats["ncrnadrug_unique_rna_human"] = int(dr_h["ncRNA_Name"].nunique())
    stats["ncrnadrug_unique_drugs_human"] = int(dr_h["Drug_Name"].nunique())
    stats["ncrnadrug_effect_values"] = {
        str(k): int(v) for k, v in dr_h["Effect"].value_counts(dropna=False).items()}

    # -------------------------------------------------------------- diseases
    disease_raws = sorted(set(hmdd["disease_raw"]) | set(lnc_h["Disease Name"].astype(str).str.strip()))
    dmap = {}
    for raw in disease_raws:
        dmap[raw] = norm_disease_key(raw)
    key_to_raws: dict[str, list[str]] = defaultdict(list)
    for raw, key in dmap.items():
        key_to_raws[key].append(raw)
    for key, raws in sorted(key_to_raws.items()):
        if len(raws) > 1:
            reviews_disease.append({
                "review_type": "same_normalised_key_multiple_raw_forms",
                "normalised_key": key, "raw_forms": "; ".join(sorted(raws)),
                "action": "kept as ONE disease node (identical after canonicalisation); raw forms preserved",
            })
    sq_to_keys: dict[str, list[str]] = defaultdict(list)
    for key in key_to_raws:
        sq_to_keys[squeezed(key)].append(key)
    for sq, keys in sorted(sq_to_keys.items()):
        if len(keys) > 1:
            reviews_disease.append({
                "review_type": "likely_synonym_collision_candidate_DO_NOT_AUTO_MERGE",
                "normalised_key": " | ".join(sorted(keys)), "raw_forms": "",
                "action": "flagged only; nodes kept separate pending MeSH/DOID curation",
            })
    disease_keys = sorted(key_to_raws.keys())
    disease_id = {k: f"DIS{i:05d}" for i, k in enumerate(disease_keys)}
    diseases = pd.DataFrame([{
        "disease_id": disease_id[k], "normalised_key": k,
        "raw_names": "; ".join(sorted(key_to_raws[k])),
        "n_raw_forms": len(key_to_raws[k]),
        "mesh_id": "", "doid": "",
        "ontology_status": "not_mapped_no_reliable_source_file_at_hand",
    } for k in disease_keys])
    stats["diseases_total_nodes"] = int(len(diseases))
    stats["diseases_raw_union"] = int(len(disease_raws))

    # ------------------------------------------------------------------ RNAs
    # Node universe: feature RNAs + mapped matures + LncRNADisease symbols
    # + ncRNADrug human symbols. Precursor names are NOT nodes; they live in
    # the mapping table and on edges as source_name.
    rna_type: dict[str, str] = {}
    rna_precursor: dict[str, set] = defaultdict(set)
    rna_accession: dict[str, str] = {}
    for _, r in mapping.iterrows():
        rna_type[r["mature_name"]] = "miRNA"
        rna_accession[r["mature_name"]] = r["mature_accession"]
        rna_precursor[r["mature_name"]].add(r["precursor_name"])
    for sym, cat in zip(lnc_h["ncRNA Symbol"], lnc_h["ncRNA Category"]):
        if pd.isna(sym) or not str(sym).strip():
            continue
        sym, cat = str(sym).strip(), str(cat).strip()
        rna_type.setdefault(sym, {"LncRNA": "lncRNA", "miRNA": "miRNA"}.get(cat, cat.lower()))
    for sym, typ in zip(dr_h["ncRNA_Name"], dr_h["ncRNA_Type"]):
        if pd.isna(sym) or not str(sym).strip():
            continue
        rna_type.setdefault(str(sym).strip(), str(typ).strip())
    for n in rna_feat_names:
        rna_type.setdefault(n, "miRNA" if ("miR" in n or "let-" in n or "mir-" in n) else "ncRNA")
    # ---- Species leak fix: miRNA-style names with a non-hsa species
    # prefix (mmu-, rno-, ebv-, hsv1-, kshv-, pxy-, bta-, ... and the
    # unverified 'novel-' prefix) entered the node universe via the
    # feature-table backfill and via association symbols whose source
    # Species column said Homo sapiens. They were previously labelled
    # species="human_symbol". Now: species is labelled truthfully
    # from the prefix, every such node is recorded in exclusions.csv,
    # and the PRIMARY release is human-only — these nodes (and their
    # edges, routed at edge-build time) go to supplementary files.
    nonhuman_rnas = sorted(n for n in rna_type if is_nonhuman_rna(n))
    supp_rna_id = {n: f"NRNA{i:05d}" for i, n in enumerate(nonhuman_rnas)}
    supp_rnas = pd.DataFrame([{
        "rna_id": supp_rna_id[n], "rna_name": n, "rna_type": rna_type[n],
        "species": mirna_species_prefix(n),
        "mirbase_accession": rna_accession.get(n, ""),
        "precursor_names": ";".join(sorted(rna_precursor.get(n, []))),
        "has_rnafm_feature": n in rna_feat_idx,
        "feature_index": rna_feat_idx.get(n, -1),
    } for n in nonhuman_rnas])
    for n in nonhuman_rnas:
        n_assoc = int((dr_h["ncRNA_Name"].astype(str).str.strip() == n).sum()
                      + (lnc_h["ncRNA Symbol"].astype(str).str.strip() == n).sum())
        exclusions.append({
            "entity": n, "entity_type": "rna",
            "source": "dataset-v2 node universe (feature-table backfill / association symbols)",
            "n_rows": n_assoc,
            "reason": (f"non-hsa miRNA species prefix '{mirna_species_prefix(n)}' "
                       "(not human); excluded from human-only primary release, "
                       "kept in non-human supplementary files")})
    stats["rna_nodes_nonhuman_excluded_to_supplementary"] = int(len(nonhuman_rnas))
    stats["rna_nodes_nonhuman_with_feature"] = int(
        sum(1 for n in nonhuman_rnas if n in rna_feat_idx))
    stats["rna_nodes_nonhuman_by_prefix"] = {
        str(k): int(v) for k, v in pd.Series(
            [mirna_species_prefix(n) for n in nonhuman_rnas]).value_counts().items()}
    for n in nonhuman_rnas:
        del rna_type[n]
    rna_names_sorted = sorted(rna_type.keys(), key=lambda s: (s.lower(), s))
    rna_id = {n: f"RNA{i:05d}" for i, n in enumerate(rna_names_sorted)}
    rnas = pd.DataFrame([{
        "rna_id": rna_id[n], "rna_name": n, "rna_type": rna_type[n],
        "species": "hsa" if n.startswith("hsa-") else "human_symbol",
        "mirbase_accession": rna_accession.get(n, ""),
        "precursor_names": ";".join(sorted(rna_precursor.get(n, []))),
        "has_rnafm_feature": n in rna_feat_idx,
        "feature_index": rna_feat_idx.get(n, -1),
    } for n in rna_names_sorted])
    stats["rna_nodes_total"] = int(len(rnas))
    stats["rna_nodes_with_feature"] = int(rnas["has_rnafm_feature"].sum())

    # ----------------------------------------------------------------- drugs
    drug_names = sorted(set(dr_h["Drug_Name"].astype(str).str.strip()) | set(drug_feat_names),
                        key=lambda s: (s.lower(), s))
    drug_id = {n: f"DRUG{i:05d}" for i, n in enumerate(drug_names)}
    def salt_base(name: str) -> str:
        toks = re.sub(r"[^a-z0-9 ]", " ", name.lower()).split()
        while toks and toks[-1] in SALT_SUFFIXES:
            toks.pop()
        return " ".join(toks)
    base_groups: dict[str, list[str]] = defaultdict(list)
    for n in drug_names:
        base_groups[salt_base(n)].append(n)
    drug_review = []
    for base, members in sorted(base_groups.items()):
        if len(members) > 1:
            drug_review.append({
                "review_type": "salt_or_form_group_candidate_DO_NOT_MERGE",
                "base_name": base, "members": "; ".join(sorted(members)),
                "action": "all kept as separate drug nodes; group flag only",
            })
    drugs = pd.DataFrame([{
        "drug_id": drug_id[n], "drug_name": n,
        "salt_base_group": salt_base(n),
        "in_salt_group": len(base_groups[salt_base(n)]) > 1,
        "drugbank_id": "",
        "has_chemberta_feature": n in drug_feat_idx,
        "feature_index": drug_feat_idx.get(n, -1),
    } for n in drug_names])
    # fill DrugBank IDs from DR_Curated where unambiguous
    dbmap = (dr_h.dropna(subset=["DrugBank_ID"])
             .groupby(dr_h["Drug_Name"].astype(str).str.strip())["DrugBank_ID"]
             .agg(lambda s: sorted(set(s.astype(str)))))
    for i, row in drugs.iterrows():
        ids = dbmap.get(row["drug_name"])
        if ids is not None and len(ids) == 1:
            drugs.at[i, "drugbank_id"] = ids[0]
    stats["drug_nodes_total"] = int(len(drugs))
    stats["drug_nodes_with_feature"] = int(drugs["has_chemberta_feature"].sum())
    stats["drug_salt_groups_flagged"] = int(len(drug_review))

    # ------------------------------------------------------- RNA-disease edges
    edge_rows: list[dict] = []
    supp_rd_rows: list[dict] = []  # non-human RNA-disease rows, if any
    unmapped_prec: dict[str, int] = defaultdict(int)
    hmdd_mapped_rows = 0
    hmdd_family_rows = 0
    for _, r in hmdd.iterrows():
        prec = r["miRNA"]
        mats = name_to_matures.get(prec.lower())
        mtype = "precursor_to_mature_mirbase_gff3"
        locus_amb = False
        if not mats and prec.lower() in family_to_matures:
            mats = family_to_matures[prec.lower()]
            mtype = "precursor_family_to_mature_via_numbered_loci"
            locus_amb = True
            hmdd_family_rows += 1
        dkey = dmap[r["disease_raw"]]
        if not mats:
            unmapped_prec[prec] += 1
            continue
        hmdd_mapped_rows += 1
        amb = len(mats) > 1
        for m in sorted(mats.values(), key=lambda x: x["name"]):
            edge_rows.append({
                "rna_name": m["name"], "disease_key": dkey,
                "source": "HMDD v4.0", "source_rna_name": prec,
                "mapping_type": mtype, "locus_ambiguous": locus_amb,
                "arm_ambiguous": amb,
                "pmid": str(r["PMID"]), "evidence_code": str(r["code"]),
            })
    stats["hmdd_rows_mapped_via_family_loci"] = int(hmdd_family_rows)
    stats.update(stats_family)
    for prec, cnt in sorted(unmapped_prec.items()):
        exclusions.append({"entity": prec, "entity_type": "rna", "source": "HMDD v4.0",
                           "n_rows": int(cnt),
                           "reason": "human precursor with no mature product in miRBase hsa.gff3 v23.1 (unmapped; no edge emitted)"})
    stats["hmdd_rows_mapped_to_mature"] = int(hmdd_mapped_rows)
    stats["hmdd_rows_unmapped"] = int(len(hmdd) - hmdd_mapped_rows)
    stats["hmdd_unique_precursors_unmapped"] = int(len(unmapped_prec))
    stats["hmdd_precursors_mapped"] = int(hmdd["miRNA"].nunique() - len(unmapped_prec))

    lnc_direct = 0
    for _, r in lnc_h.iterrows():
        if pd.isna(r["ncRNA Symbol"]) or pd.isna(r["Disease Name"]):
            continue
        sym = str(r["ncRNA Symbol"]).strip()
        dkey = norm_disease_key(str(r["Disease Name"]).strip())
        if dkey not in disease_id:
            continue
        if is_nonhuman_rna(sym):
            supp_rd_rows.append({
                "rna_name": sym, "disease_key": dkey, "source": LNC_SOURCE_LABEL,
                "source_rna_name": sym, "mapping_type": "direct_symbol_nonhuman",
                "locus_ambiguous": False, "arm_ambiguous": False,
                "pmid": "" if pd.isna(r["PubMed ID"]) else str(r["PubMed ID"]),
                "evidence_code": str(r["ncRNA Category"])})
            continue
        lnc_direct += 1
        pmid = r["PubMed ID"]
        edge_rows.append({
            "rna_name": sym, "disease_key": dkey,
            "source": LNC_SOURCE_LABEL, "source_rna_name": sym,
            "mapping_type": "direct_symbol", "locus_ambiguous": False,
            "arm_ambiguous": False,
            "pmid": "" if pd.isna(pmid) else str(int(pmid)) if float(pmid).is_integer() else str(pmid),
            "evidence_code": str(r["ncRNA Category"]),
        })
    stats["lncrnadisease_rows_used"] = int(lnc_direct)

    edf = pd.DataFrame(edge_rows)
    # Aggregate evidence rows -> one edge per (rna, disease, source):
    # PMIDs preserved as a sorted semicolon list; nothing is dropped silently.
    agg = (edf.groupby(["rna_name", "disease_key", "source", "source_rna_name",
                        "mapping_type", "locus_ambiguous", "arm_ambiguous"], as_index=False)
           .agg(pmids=("pmid", lambda s: ";".join(sorted({x for x in s if x}))),
                n_evidence_rows=("pmid", "size"),
                evidence_codes=("evidence_code",
                                lambda s: ";".join(sorted({x for x in s if x and x != "nan"})))))
    agg["rna_id"] = agg["rna_name"].map(rna_id)
    agg["disease_id"] = agg["disease_key"].map(disease_id)
    agg = agg.sort_values(["rna_name", "disease_key", "source"]).reset_index(drop=True)
    agg.insert(0, "edge_id", [f"RD{i:06d}" for i in range(len(agg))])
    edges_rd = agg.rename(columns={"pmids": "pmid_list"})[
        ["edge_id", "rna_id", "rna_name", "disease_id", "disease_key", "source",
         "source_rna_name", "mapping_type", "locus_ambiguous", "arm_ambiguous",
         "pmid_list", "n_evidence_rows", "evidence_codes"]]
    stats["edges_rna_disease_total"] = int(len(edges_rd))
    stats["edges_rna_disease_unique_pairs"] = int(
        edges_rd.drop_duplicates(["rna_id", "disease_id"]).shape[0])
    stats["edges_rna_disease_by_source"] = {
        str(k): int(v) for k, v in edges_rd["source"].value_counts().items()}
    stats["distinct_rnas_with_disease_edge"] = int(edges_rd["rna_id"].nunique())
    stats["distinct_rnas_with_disease_edge_and_feature"] = int(
        edges_rd[edges_rd["rna_name"].isin(rna_feat_idx)]["rna_id"].nunique())
    stats["distinct_diseases_with_edge"] = int(edges_rd["disease_id"].nunique())
    stats["edges_arm_ambiguous"] = int(edges_rd["arm_ambiguous"].sum())
    stats["edges_arm_unambiguous_single_product"] = int((~edges_rd["arm_ambiguous"]).sum())
    # Guide-arm-only comparison: no guide annotation exists in miRBase files
    # at hand, so guide-only subset = single-product (unambiguous) edges only.
    stats["guide_arm_note"] = ("miRBase hsa.gff3/mature.fa contain no guide/dominant-arm "
                               "annotation; guide-arm-only subset therefore equals the "
                               "single-product unambiguous edges; two-arm precursors are "
                               "excluded rather than guessed.")

    # ---------------------------------------------------------- RNA-drug edges
    # SAME precursor->mature mapping policy as the disease side:
    # ncRNADrug human rows whose RNA name is a precursor-style symbol
    # (e.g. hsa-miR-4262, hsa-miR-107, hsa-let-7c) are expanded through
    # the miRBase mapping to BOTH mature arms, flagged arm_ambiguous;
    # family names resolve via numbered loci, flagged locus_ambiguous.
    # Names that are already mature, or non-miRNA symbols (lnc/circ/
    # gene), or precursor-style names with no miRBase mapping, are kept
    # direct. Non-human miRNA names go to the supplementary file.
    mature_name_set = set(rna_accession.keys())
    dr_rows = []
    supp_dr_rows = []
    dr_rows_direct = dr_rows_mapped = dr_rows_family = 0
    dr_source_rnas_expanded: set[str] = set()
    dr_source_rnas_unmapped_precursor: set[str] = set()
    for _, r in dr_h.iterrows():
        if pd.isna(r["ncRNA_Name"]) or pd.isna(r["Drug_Name"]):
            continue
        sym = str(r["ncRNA_Name"]).strip()
        drug = str(r["Drug_Name"]).strip()
        if drug not in drug_id:
            continue
        base = {
            "drug_name": drug,
            "phenotype_effect": "" if pd.isna(r["Effect"]) else str(r["Effect"]).strip().lower(),
            "phenotype_disease": "" if pd.isna(r["Phenotype"]) else str(r["Phenotype"]).strip(),
            "condition": "" if pd.isna(r["Condition"]) else str(r["Condition"]).strip(),
            "pmid": "" if pd.isna(r["PMID"]) else str(int(r["PMID"])) if float(r["PMID"]).is_integer() else str(r["PMID"]),
            "source": "ncRNADrug DR_Curated", "source_rna_name": sym,
        }
        if is_nonhuman_rna(sym):
            supp_dr_rows.append({**base, "rna_name": sym,
                                 "mapping_type": "direct_symbol_nonhuman",
                                 "locus_ambiguous": False, "arm_ambiguous": False})
            continue
        if sym not in rna_id:
            continue
        mats = None
        mtype = "direct_symbol"
        locus_amb = False
        if sym in mature_name_set:
            mtype = "direct_mature_name"
        elif sym.lower() in name_to_matures:
            mats = name_to_matures[sym.lower()]
            mtype = "precursor_to_mature_mirbase_gff3"
        elif sym.lower() in family_to_matures:
            mats = family_to_matures[sym.lower()]
            mtype = "precursor_family_to_mature_via_numbered_loci"
            locus_amb = True
        if mats:
            if mtype == "precursor_family_to_mature_via_numbered_loci":
                dr_rows_family += 1
            else:
                dr_rows_mapped += 1
            dr_source_rnas_expanded.add(sym)
            amb = len(mats) > 1
            for m in sorted(mats.values(), key=lambda x: x["name"]):
                dr_rows.append({**base, "rna_name": m["name"], "mapping_type": mtype,
                                "locus_ambiguous": locus_amb, "arm_ambiguous": amb})
        else:
            dr_rows_direct += 1
            if mirna_species_prefix(sym) == "hsa" and sym not in mature_name_set:
                dr_source_rnas_unmapped_precursor.add(sym)
            dr_rows.append({**base, "rna_name": sym, "mapping_type": mtype,
                            "locus_ambiguous": False, "arm_ambiguous": False})
    ddf = pd.DataFrame(dr_rows)
    stats["ncrnadrug_rows_used_human_in_nodes"] = int(
        dr_rows_direct + dr_rows_mapped + dr_rows_family)
    stats["ncrnadrug_rows_direct"] = int(dr_rows_direct)
    stats["ncrnadrug_rows_expanded_precursor_locus"] = int(dr_rows_mapped)
    stats["ncrnadrug_rows_expanded_family_locus"] = int(dr_rows_family)
    stats["ncrnadrug_source_rnas_expanded"] = int(len(dr_source_rnas_expanded))
    stats["ncrnadrug_source_rnas_unmapped_precursor_style"] = int(
        len(dr_source_rnas_unmapped_precursor))
    stats["ncrnadrug_rows_nonhuman_to_supplementary"] = int(len(supp_dr_rows))

    def agg_drug_edges(rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return (df.groupby(["rna_name", "drug_name", "phenotype_effect", "source_rna_name",
                            "mapping_type", "locus_ambiguous", "arm_ambiguous"], as_index=False)
                .agg(pmid_list=("pmid", lambda s: ";".join(sorted({x for x in s if x}))),
                     n_evidence_rows=("pmid", "size"),
                     phenotype_diseases=("phenotype_disease",
                                         lambda s: ";".join(sorted({x for x in s if x}))),
                     conditions=("condition", lambda s: ";".join(sorted({x for x in s if x})))))

    dagg = agg_drug_edges(dr_rows)
    dagg["rna_id"] = dagg["rna_name"].map(rna_id)
    dagg["drug_id"] = dagg["drug_name"].map(drug_id)
    dagg["source"] = "ncRNADrug DR_Curated"
    dagg = dagg.sort_values(["rna_name", "drug_name", "phenotype_effect"]).reset_index(drop=True)
    dagg.insert(0, "edge_id", [f"RDr{i:06d}" for i in range(len(dagg))])
    edges_rdrug = dagg[["edge_id", "rna_id", "rna_name", "drug_id", "drug_name",
                        "phenotype_effect", "phenotype_diseases", "conditions",
                        "pmid_list", "n_evidence_rows", "source", "source_rna_name",
                        "mapping_type", "locus_ambiguous", "arm_ambiguous"]]
    stats["edges_rna_drug_total"] = int(len(edges_rdrug))
    stats["edges_rna_drug_unique_pairs"] = int(
        edges_rdrug.drop_duplicates(["rna_id", "drug_id"]).shape[0])
    stats["distinct_rnas_with_drug_edge"] = int(edges_rdrug["rna_id"].nunique())
    stats["edges_rna_drug_arm_ambiguous"] = int(edges_rdrug["arm_ambiguous"].sum())
    stats["distinct_mature_rnas_from_expansion"] = int(
        edges_rdrug[edges_rdrug["mapping_type"].isin(
            ["precursor_to_mature_mirbase_gff3",
             "precursor_family_to_mature_via_numbered_loci"])]["rna_id"].nunique())
    # Supplementary (non-human) RNA-drug edges, same aggregation.
    sagg = agg_drug_edges(supp_dr_rows)
    if len(sagg):
        sagg["rna_id"] = sagg["rna_name"].map(supp_rna_id)
        sagg["drug_id"] = sagg["drug_name"].map(drug_id)
        sagg["source"] = "ncRNADrug DR_Curated"
        sagg = sagg.sort_values(["rna_name", "drug_name", "phenotype_effect"]).reset_index(drop=True)
        sagg.insert(0, "edge_id", [f"SRDr{i:06d}" for i in range(len(sagg))])
        edges_rdrug_supp = sagg[["edge_id", "rna_id", "rna_name", "drug_id", "drug_name",
                                 "phenotype_effect", "phenotype_diseases", "conditions",
                                 "pmid_list", "n_evidence_rows", "source", "source_rna_name",
                                 "mapping_type", "locus_ambiguous", "arm_ambiguous"]]
    else:
        edges_rdrug_supp = pd.DataFrame(columns=edges_rdrug.columns)
    stats["edges_rna_drug_nonhuman_supplementary"] = int(len(edges_rdrug_supp))
    stats["distinct_rnas_nonhuman_supplementary"] = int(
        edges_rdrug_supp["rna_name"].nunique()) if len(edges_rdrug_supp) else 0
    # Conflicting phenotypes: same (rna, drug) with >1 distinct effect.
    pair_effects = (ddf.groupby(["rna_name", "drug_name"])["phenotype_effect"]
                    .agg(lambda s: sorted({x for x in s if x})))
    conflict_rows = []
    for (rna, drug), effs in pair_effects.items():
        if len(effs) > 1:
            conflict_rows.append({
                "review_type": "conflicting_phenotype_same_rna_drug_pair",
                "rna_name": rna, "drug_name": drug,
                "phenotypes": "; ".join(effs),
                "action": "both phenotypes kept as separate edges; pair flagged, never collapsed",
            })
    stats["rna_drug_conflicting_pairs"] = int(len(conflict_rows))

    # ----------------------------------------------------------------- write
    mapping_out = mapping.sort_values(["precursor_name", "mature_name"]).reset_index(drop=True)
    mapping_out.to_csv(out / "mapping_precursor_mature.csv", index=False)
    rnas.to_csv(out / "nodes_rna.csv", index=False)
    drugs.to_csv(out / "nodes_drug.csv", index=False)
    diseases.to_csv(out / "nodes_disease.csv", index=False)
    edges_rd.to_csv(out / "edges_rna_disease.csv", index=False)
    edges_rdrug.to_csv(out / "edges_rna_drug.csv", index=False)
    # Non-human supplementary package (NOT part of the primary release).
    supp_rnas.to_csv(out / "nodes_rna_nonhuman_supplementary.csv", index=False)
    edges_rdrug_supp.to_csv(out / "edges_rna_drug_nonhuman_supplementary.csv", index=False)
    stats["edges_rna_disease_nonhuman_supplementary_rows"] = int(len(supp_rd_rows))
    if supp_rd_rows:
        sdf = pd.DataFrame(supp_rd_rows)
        sdf["rna_id"] = sdf["rna_name"].map(supp_rna_id)
        sdf["disease_id"] = sdf["disease_key"].map(disease_id)
        sdf.to_csv(out / "edges_rna_disease_nonhuman_supplementary.csv", index=False)
    pd.DataFrame(exclusions).sort_values(["source", "entity"]).to_csv(
        out / "exclusions.csv", index=False)
    pd.DataFrame(reviews_disease).to_csv(out / "review_disease_synonyms.csv", index=False)
    pd.DataFrame(drug_review).to_csv(out / "review_drug_salts.csv", index=False)
    pd.DataFrame(conflict_rows, columns=["review_type", "rna_name", "drug_name",
                                         "phenotypes", "action"]).to_csv(
        out / "review_rna_drug_conflicts.csv", index=False)
    # Guide-arm comparison table (counts only; see note in stats).
    guide = pd.DataFrame([
        {"subset": "primary_both_arms_arm_ambiguous_flagged",
         "rna_disease_edges": stats["edges_rna_disease_total"],
         "distinct_rnas": stats["distinct_rnas_with_disease_edge"]},
        {"subset": "unambiguous_only_single_product_precursors_or_direct_symbols",
         "rna_disease_edges": stats["edges_arm_unambiguous_single_product"],
         "distinct_rnas": int(edges_rd[~edges_rd["arm_ambiguous"]]["rna_id"].nunique())},
        {"subset": "guide_arm_only_evidence_based",
         "rna_disease_edges": stats["edges_arm_unambiguous_single_product"],
         "distinct_rnas": int(edges_rd[~edges_rd["arm_ambiguous"]]["rna_id"].nunique())},
    ])
    guide.to_csv(out / "guide_arm_comparison.csv", index=False)
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
