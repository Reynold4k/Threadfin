# Threadfin tutorials (01–09)

Every tutorial below is written in **plain, beginner-friendly English** assuming zero prior clone-analysis experience. Each tutorial shows **what to copy and run**, **what the output looks like**, and **how to interpret every single number**.

### Quick picker: which tutorial should I open first?

| If you are... | Open this tutorial |
|---|---|
| Brand new to clone-level analysis | [Background & Why Threadfin](../background.md) → **[Tutorial 01](01_getting_started.md)** |
| Running Threadfin on your own 10x / AIRR scRNA+BCR data | [Reading Your Data](../reading_data.md) → **[Tutorial 02](02_your_data.md)** |
| Working on **Spatial V(D)J** (Visium + PacBio, 10-µm AIR-SPACE, SIRUP) | **[Tutorial 08: Spatial V(D)J Biology](08_spatial_vdj_biology.md)** |
| Asking *which genes drive each clone axis* or tracing branching trajectories | **[Tutorial 09: Interpretability & Trajectories](09_interpretability_and_trajectories.md)** |
| Analysing **T cells (scTCR + pMHC/CITE-seq)** or **CRISPR/LARRY barcodes** | **[Tutorial 07: T Cells & Barcodes](07_tcells_barcodes_and_spatial.md)** |

---

## Complete tutorial index

| # | Tutorial | Data & time | What you will learn |
|---|---|---|---|
| **01** | [Getting Started](01_getting_started.md) | Simulated (offline) · ~1 min | Run `tf.run()` end to end with known ground truth, read every line of `result.summary()`, inspect the 4-panel figure, save and reload results |
| **02** | [Your Own Data](02_your_data.md) | Your 10x / AIRR files | QC checklist, choosing `donor_key` / `sample_key` / `strata_key` / `batch_key`, testing held-out labels, spotting `sample_level=True` batch confounds, projecting programmes onto cells |
| **03** | [The Clone Map](03_clone_map.md) | Simulated (offline) · ~1 min | How automatic map tuning avoids fake islands, scoring maps with `tl.map_quality`, hand-tuning layouts, and what a clone map does and does *not* show |
| **04** | [Step by Step](04_step_by_step.md) | Simulated (offline) · ~2 min | Calling every `tf.pp` / `tf.tl` / `tf.pl` step directly, custom embeddings (`X_scvi`), comparing `hybrid` vs `kernel` vs `mean`, continuous `landscape_genes`, and `gene_heritability` |
| **05** | [From GEO to Results (Notebook)](05_end_to_end_tutorial.ipynb) | Public GEO (`GSE287123`) · ~5 min | Complete real-data Jupyter notebook: download from GEO, hashtag demux, Dandelion paired clone calling, Threadfin analysis, and checking crossed library controls ([environment.yml](environment.yml)) |
| **06** | [Time, Tissue & Evolution](06_time_tissue_and_evolution.md) | Longitudinal / trees | `tl.clonal_memory`, `tl.export_lag` (SHM & days), within-clone mutation trees (`tl.lineage_forest`, `tl.lineage_heritability`, `phylo.lineage_power`), and frozen cross-cohort transfer (`pp.FrozenExpressionModel`, `StateDensityModel`) |
| **07** | [T Cells, Barcodes & Spatial Overview](07_tcells_barcodes_and_spatial.md) | CD8+ T / barcodes | Running Threadfin on scTCR + CITE-seq / pMHC (`scirpy`), CRISPR / LARRY lineage barcodes (`obs["clone_id"]`), and bridging to spatial V(D)J |
| **08** | [Spatial V(D)J Biology](08_spatial_vdj_biology.md) | Visium / Slide-seq / SIRUP | Native `tf.sp` workflow: dominant-clone assignment, B/lineage-intrinsic panel renormalization, zero-shared-spot spatial co-localization, 3-D serial-section persistence, and multi-compartment bridging clones |
| **09** | [Interpretability & Trajectories](09_interpretability_and_trajectories.md) | Offline / any repertoire | Gene & state attribution (`tl.explain_profiles`), size-controlled clone diversity (`tl.clone_diversity`), `state_spread`/`bridging_score`, 2-D/3-D FeatureMAP-GVA, and geodesic pseudotime (`tl.clone_pseudotime`, `tl.branch_dynamics`) |

Need help loading a specific file format first? Check [Reading Your Data](../reading_data.md). Hit a warning or error? Check the [FAQ](../faq.md).
