# The Threadfin manuscript: status, datasets, validation and code

This directory organizes the analyses, case studies, benchmarks, and reproduction code behind the preprint:

> **Threadfin infers relationships between immune clones from paired single-cell RNA and receptor sequencing**
> Chen Zhu, Yang Yang, Zhian Chen & Zewen Kelvin Tuong

---

## 1. Current status (December 2026 — `threadfin v4.7.0`)

| Item | Status |
|---|---|
| **Software version** | `threadfin 4.7.0` (Python, PyPI + Bioconda) · `threadfinR 0.1.0` (R companion) |
| **Zenodo archive DOI** | [10.5281/zenodo.23824521](https://doi.org/10.5281/zenodo.23824521) |
| **Main figures** | **5** (`Fig. 1` overview; `Fig. 2` 9-dataset diagnostics & *Plasmodium*; `Fig. 3` spontaneous GC diversity & gut GC→ASC path; `Fig. 4` RBD crossed-library division reporter; `Fig. 5` 19-cohort CSR/SHM, 9-month vaccine ELISA/RMB/BM/ΔSHM, pre-vaccine flu recall, single-cell sister-context test, 184k human CD8+ T-cell 50-pMHC + CITE-seq, and 10-task Kernel vs Mean bias–variance analysis) |
| **Supplementary figures** | **8** (`Supp. Figs. 1–6` discovery detail & controls; `Supp. Fig. 7` extended 19-cohort scBCR UMAPs, within-donor replication & intraclonal 3'−5' shift; `Supp. Fig. 8` zero-spatial-training cross-modal transfer across Tonsil, SIRUP MG thymus, AIR-SPACE 10/15 µm & Stereo-XCR-seq PCR-scrambled assay-QC controls) |
| **Supplementary tables** | **3** (`Table 1` discovery cohorts & settings; `Table 2` coherence & profile-association statistics; `Table 3` orthogonal validation cohorts across scBCR, CD8+ T-cell dCODE/CITE-seq, and spatial V(D)J) |
| **Preprint package** | Separate Text `.docx` (`145`-word Abstract, `4,842`-word Main+Results+Discussion, `63` sequential references, `6` display + `81` inline native OMML math expressions across `20` paragraphs, `0` embedded figures) and Figures `.docx` (`14` plates embedded at ≥600 dpi + Tables 1–3) |

---

## 2. Headline results by figure

- **Figures 1–2 (Framework & discovery diagnostics):** Across 8 of 9 discovery datasets with >100 clones, clone identity explains `12%–74%` of expression variance (within-sample shuffled null `0.6%–28%`, `P = 0.002`), including sparse *Plasmodium* data where `830/1,015` clones have only 2 cells (`ICC = 0.451`), separating transcriptionally identical plasmablasts by whether their clone also contains GC B cells.
- **Figure 3 (Spontaneous GC diversity & gut GC→ASC trajectory):** Orders spontaneous-GC clones from single-state ASCs to multi-state memory-enriched clones (`ρ = −0.742`, independent of clone size; `8/8` mice) and resolves a cross-tissue gut path from inductive-site GCs through bridging clones (`131/146` GC+ASC; `128/146` cross-tissue) to lamina-propria IgA ASCs and nonGC-sorted ASC clones.
- **Figure 4 (Library-controlled division tracking):** In RBD H2B–mCherry mice with division gates swapped across shared libraries, clone profiles track recent division in nearly the same direction across cohorts (`cosine = 0.89` vs `−1` for library batch; `10/10` mice).
- **Figure 5 & Supplementary Fig. 7 (Receptor-blind orthogonal & cross-lineage validation):**
  - **19 scBCR cohorts (`1,123,115` cells; `42,900` clones):** Significant CSR or SHM association in `17/19` cohorts (`P < 0.01`; `5/5` external cohorts `P = 0.0005`), disjoint-half 10NN up to `ρ = 0.69` CSR (`GSE171703`) & `0.75` SHM (`GSE317492`), overall 5'→3' human *IGH* shift with distinct *IGHA2*, and intra-clone 3' > 5' sister ordering.
  - **Prospective human BNT162b2 vaccine (`GSE195673`, early `d28–60` LN only, strict LODO):** Wet-lab Spike ELISA `0.740` (`kernel+size` vs size `0.589`; matched-size GC+LNPC OR = `3.54–5.41`), 2–5 mo LN GC `0.624` (`kernel > mean P = 0.011`), 6-mo bulk Blood RMB `0.835` (`+0.041` above full BCR baseline `0.793, P < 0.0005`), 7–9 mo BM LLPC `0.850` (`mean+size`; 149/176 pre-existing non-Spike lineages), and 2–8 mo bulk ΔSHM `ρ = +0.367 (P = 2.2 × 10⁻²⁶)`.
  - **Pre-vaccine human influenza recall (`GSE175522`, `d0 → d7`):** Adding day-0 Threadfin to day-0 BCR features raises LODO recall AUROC from `0.634` to `0.791` (`+0.157, P < 0.0005`), replicating in `6/6` unseen donors (`0.62–0.94`).
  - **Leave-self-out sister-cell test:** Across `254` 1-to-1 GEX-matched single GC B-cell pairs, sister mean alone (`0` self RNA) predicts Spike ELISA at `0.714` vs cell GEX `0.644` (`P = 0.012`), and adding sister profiles improves 6-mo Blood RMB (`0.647→0.722, P < 0.0005`), isotype switch (`0.818→0.850, P = 0.003`), all-GC late LN (`0.508→0.582`, clone-clustered boot `P = 0.002`), and own V-SHM (`ρ = 0.202→0.267, P < 0.0005`).
  - **Human CD8+ T cells (`184,443` TCR+ cells, 0 TCR genes) & Kernel vs Mean tradeoff:** Physical 50-pMHC LODO `0.98` (EBV vs Flu, 2 Flu+ donors) & `0.92` (CMV vs Flu), disjoint-half CITE-seq (`CD45RA 0.48`, `CD45RO 0.47`, `HLA-DR 0.44`, `PD-1 0.40`, `HLA-DR SD 0.27`), and an honest 10-task `Kernel − Mean` bias–variance benchmark (`Kernel` leads on 2–5 mo LN GC `+0.037` and CMV-vs-other `+0.018`; lower-variance `Mean` leads by `0.016–0.106` on unimodal effector/homing tasks).
- **Supplementary Fig. 8 (Spatial cross-modal transfer & assay-QC):** Frozen scBCR transfer (`FrozenExpressionModel`, 0 spatial training) localizes H&E GCs (`SIRUP` pooled AUROC `0.889`, GC distance `ρ = 0.438`, 16-block `P = 0.017`; `AIR-SPACE` D21 `0.779`), exposes Visium bystander-cell mixing, resolves a GEX-matched extrafollicular SHM split (`5.48%` vs `7.62%`, `P = 1.6 × 10⁻⁴`), and flags PCR-scrambled `Stereo-XCR-seq` libraries (`ICC P = 0.38, 0.92`).

---

## 3. Repository layout for reproduction

- [`figures/`](figures/README.md) — discovery figure build scripts (Figs. 1–4 and Supp. Figs. 1–6)
- [`case_studies/`](case_studies/) — per-dataset preprocessing and discovery analysis scripts
- [`benchmarking/`](benchmarking/README.md) — cross-tool comparison (`clone2vec`, `Clonotrace`, `Benisse`, `CoNGA`, `scirpy`)
- [`analyses/`](analyses/) — sensitivity sweeps, scalability to 1M cells, paired-chain verification, and negative-control lineage barcode tests (`LARRY`, `WATERMELON`)
- See [`docs/benchmarks.md`](../docs/benchmarks.md) for concise summary tables.
