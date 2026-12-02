# Pathway-Bridge Feasibility — VERDICT: NOT DEFENSIBLE (do not build yet)

**Arm:** ARM 3 (pathway-bridge control for ASMSG, analogous to RGCNMDA's pathway bridge; ASMSG's own bridge is drugs)
**Date:** 2026-12-02 (access/verification date for all sources below)
**Population:** dataset-v2 — 932 trainable RNAs (all mature miRNAs, RNA-FM-feature-aligned, with ≥1 disease edge; 914 `hsa-miR-*` + 18 `hsa-let-*`-style names, each with miRBase MIMAT accession) and 2,483 disease nodes (name strings only; `mesh_id`/`doid` empty, `ontology_status=not_mapped…`).

## Decision rule stated in advance

Build only if **all** of: (1) every source's licence permits research use and keeping derived edges in this package; (2) coverage is **measured, not assumed**, at ≥50% of the 932 RNAs **and** ≥50% of diseases (all 2,483, and of the 2,163 diseases linked to trainable RNAs) receiving ≥1 pathway link. Any leg failing licence, retrievability, or measured coverage → no build, no half-build.

## Per-source findings

| Source (leg) | Access (verified 2026-12-02) | Licence (from the source's own terms page) | Mapping feasibility |
|---|---|---|---|
| **Reactome** (gene→pathway) | ✅ Public bulk download, no login/key. `NCBI2Reactome.txt` downloaded in-session: 266,703 rows; 11,492 human Entrez genes with ≥1 pathway; 2,337 human pathways | ✅ **CC0 for data** — licence agreement §1(c): "All data in the Reactome database and files derived from that data are licensed under the Creative Commons Public Domain Dedication (CC0). User may copy, modify, and distribute these data, even for commercial purposes, without asking for permission." (Illustrations CC BY 4.0, software Apache-2.0 — not used here.) https://release.reactome.org/license | ✅ Entrez-ID keyed; joins cleanly to any gene leg that carries Entrez IDs |
| **miRTarBase** (miRNA→target gene) | ⚠️ Site live, "freely available without registration" (v11.0 paper), downloads advertised — **but no bulk MTI file could be retrieved in-session**: the legacy download URL (`mirtarbase.cuhk.edu.cn/php/download.php`, per Wikipedia) returns 404, the 2025 site failed to load, and the new site's (awi.cuhk.edu.cn/miRTarBase) bulk-download endpoint was not located | ❌ **No explicit data licence found.** The old `…/cache/download/LICENSE` URL is dead; secondary sources describe it only as "free for academic use". The CC BY-NC 4.0 on the NAR papers covers the *articles*, not the database. No terms page stating redistribution/derived-data rights was found | ✅ Naming is ideal *in principle*: live records use mature names + MIMAT accessions (e.g. `hsa-miR-216b-3p`, MIMAT0026721) — exactly dataset-v2's `rna_name`/`mirbase_accession`. **But RNA-side coverage is UNMEASURED** because the data file itself was not obtained |
| **KEGG** (gene→pathway, alternative) | ⚠️ Website/REST API usable by academics; bulk FTP is a **paid subscription**; API terms say it "should not be used for bulk data downloads" | ❌ **Excluded.** Legal page: "KEGG is an original database product, copyright Kanehisa Laboratories… Non-academic users must understand that KEGG is not a public database… Non-academic use of KEGG requires a commercial license." (kegg.jp/kegg/legal.html, updated 2024-10-01). No redistribution right for derived gene sets (miRPathDB 2027 likewise states it excluded KEGG because it holds no licence permitting redistribution of its gene sets) | n/a — licence excludes it before mapping matters |
| **DisGeNET** (disease→gene) | ❌ **Application-gated**: Free Academic Licence requires recognised-institution affiliation + institutional email, application review "within 7 days"; free tier is curated-sources-only (paid tiers hold most associations — e.g. PCOS: 141 genes free vs 1,948 full) | ❌ **Redistribution barred**: "Our standard licenses do not allow redistributing or reselling the entire database or a portion of it." Commercial use needs a commercial licence (disgenet.freshdesk.com licence FAQ; blog.disgenet.com academic-licence guide) | Diseases are UMLS-CUI keyed — would still need the same name→ontology mapping as CTD, so no mapping advantage to offset the licence/access failure |
| **CTD** (disease→gene) | ✅ Public bulk downloads, no login: `CTD_diseases.tsv.gz` (1.8 MB) downloaded in-session; `CTD_genes_diseases.tsv.gz` exists (3.28 GB, mostly inferred rows; direct-evidence subset must be stream-filtered — a partial in-session stream confirmed direct-evidence `marker/mechanism`/`therapeutic` rows exist for our mapped diseases, but the full scan did not finish, so disease→gene coverage is **not** claimed as measured) | ⚠️ **"All rights reserved"** — file header: "Copyright 2002-2012 MDI Biological Laboratory. All rights reserved. Copyright 2012-2026 NC State University. All rights reserved." Terms live at ctdbase.org/about/legal.jsp (captcha-gated to automated fetch). Third-party packages (e.g. Bioconductor `ctdR`) explicitly refuse to bundle CTD data and push licence compliance onto the downloader. → Research use plausible; **public redistribution of derived edges is not clearly permitted** — at most internal use + rebuild script | ✅ **Measured**: see below |

## Measured disease-name mapping (the task's key risk) — PASSES

Method (reproducible from the CTD disease vocabulary, 13,323 diseases / 74,182 synonym keys): normalise (lowercase, punctuation→space, collapse whitespace — the same convention as dataset-v2's `normalised_key`), then match in order (1) exact CTD disease name, (2) CTD synonym, (3) comma-rotation of MeSH inverted forms ("Leukemia, Myeloid, Acute" → "acute myeloid leukemia").

| Population | Exact name | + Synonym | + Rotation | **Total mapped** |
|---|---|---|---|---|
| All 2,483 diseases | 1,834 (73.9%) | 1,910 | 1,919 | **1,919 / 2,483 = 77.3%** |
| 2,163 diseases linked to trainable RNAs | — | — | — | **1,745 / 2,163 = 80.7%** |

Unmapped names are mostly non-MeSH descriptive strings inherited from LncRNADisease-style sources (e.g. "Acute Liver Injury", "Aging", "Airway Inflammation", "acute asthma") — an honest, bounded loss, not a mapping collapse. The HMDD-derived majority are MeSH terms verbatim, which is why exact matching carries most of the weight. **Disease-name mapping is therefore NOT the blocker.**

## Why the verdict is still NOT DEFENSIBLE

The bridge is a chain, and its load-bearing first leg fails on evidence, not on biology:

1. **miRNA→gene leg (miRTarBase): no verified licence + no data file + no measured coverage.** Naming compatibility is excellent, but a control arm cannot be built on an unretrieved dataset whose data licence could not be read. Substituting predicted targets (miRDB/TargetScan) was considered and rejected for this verdict: miRDB likewise publishes no explicit data licence (only "freely accessible"), and silently swapping validated→predicted targets would change what the control controls for.
2. **KEGG and DisGeNET are licence/access-excluded outright** (above), removing the two most obvious fallbacks for the pathway and disease-gene legs.
3. CTD + Reactome alone would give a disease→gene→pathway *half*-bridge with no RNA side — that is not a bridge, and building it would be exactly the half-build this arm was told not to produce. CTD's "all rights reserved" status additionally means any future CTD-derived edges must stay internal (derived CSVs + rebuild script, no public redistribution) unless NC State's terms are confirmed otherwise.

## Recommended alternative control (in priority order)

1. **Unlock the same design with one human step (preferred):** Abu (institutional UIU email) either (a) downloads the miRTarBase bulk MTI file manually from the current site and drops it in this folder, or (b) applies for the DisGeNET Free Academic Licence. With (a), the full bridge becomes buildable in one pass: miRTarBase (mature-name/MIMAT join, coverage then measured against the 932) → Reactome CC0 gene→pathway, and CTD (name→MeSH measured at 77.3%/80.7% above) → gene → Reactome, shipped as internal derived CSVs + rebuild script (CTD/miRTarBase raw files NOT redistributed). Re-run this arm's decision rule with measured RNA coverage before building.
2. **If no external disease-gene/miRNA-target data can be licensed in time — gene-free pathway proxy (buildable today, fully CC0/clean):** skip genes entirely. Assign each *disease* a pathway profile from **Reactome's own disease-pathway annotations** where the disease name matches a Reactome disease pathway (name-match, same normalisation as above), and each *miRNA* a pathway profile via **miRPathDB-style enrichment replaced by a self-computed hypergeometric enrichment of its HMDD/LncRNADisease disease set** — no, simpler and cleaner: drop the pathway arm and use a **degree-matched randomised bridge control** (the grid already has `randomised` bridge arms; a pathway-labelled randomisation is a weaker but honest control). Do not dress this up as a pathway bridge in the paper — label it a randomised-bridge control.
3. **Dropping the pathway arm entirely is defensible** if (1) is not done: the novelty claim rests on the drug bridge vs. controls; a pathway control built on unlicensed/unmeasured data would be a reviewer-visible liability, whereas an absent arm with this documented feasibility audit is not.

## Sources consulted (accessed 2026-12-02)

- Reactome licence agreement — https://release.reactome.org/license (data = CC0, §1c, quoted above)
- KEGG Copyright and Disclaimer — https://www.kegg.jp/kegg/legal.html (updated 2024-10-01)
- DisGeNET licence FAQ ("do not allow redistributing… the entire database or a portion of it") — https://disgenet.freshdesk.com/support/solutions/articles/202000087487-do-i-need-a-commercial-license-can-i-use-disgenet-data-in-my-product- ; academic licence application/7-day review — https://blog.disgenet.com/disgenet-academic-plan-free-access/
- CTD downloads + file headers — https://ctdbase.org/reports/CTD_diseases.tsv.gz ; terms pointer https://ctdbase.org/about/legal.jsp (via Bioconductor `ctdR` manual, https://bioc.r-universe.dev/ctdR/doc/manual.html)
- miRTarBase v11.0 / 2025 papers (freely available without registration; mature-name + MIMAT record format verified on live record pages) — https://awi.cuhk.edu.cn/miRTarBase/ ; legacy download URL (404) via https://en.wikipedia.org/wiki/MiRTarBase

*Scratch downloads (Reactome NCBI2Reactome.txt, CTD disease vocabulary) were used for measurement only in /tmp and are not part of this package. No existing file was modified or deleted; this note is the sole deliverable of this arm.*
