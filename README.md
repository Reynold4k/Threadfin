# Threadfin (`v1.0.0`)

**Compare immune clones—not just single cells or mixed tissue spots—across paired single-cell RNA + BCR/TCR/barcodes and Spatial V(D)J sequencing in Python.**

[![PyPI version](https://img.shields.io/pypi/v/threadfin?style=flat-square&color=2a78d6&label=PyPI)](https://pypi.org/project/threadfin/)
[![install with bioconda](https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg?style=flat-square)](https://bioconda.github.io/recipes/threadfin/README.html)
[![Python versions](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.14-2a78d6?style=flat-square)](https://www.python.org)
[![tests](https://img.shields.io/github/actions/workflow/status/Reynold4k/Threadfin/tests.yml?branch=main&style=flat-square&label=tests)](https://github.com/Reynold4k/Threadfin/actions/workflows/tests.yml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-2a78d6?style=flat-square)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23824521-2a78d6?style=flat-square)](https://doi.org/10.5281/zenodo.23824521)

> **Start here:** [Plain-English Beginner Guide](docs/background.md) · [Docs Home](docs/README.md) · [Tutorials 01–09](docs/tutorials/index.md) · [Spatial V(D)J (Tutorial 08)](docs/tutorials/08_spatial_vdj_biology.md) · [Interpretability (Tutorial 09)](docs/tutorials/09_interpretability_and_trajectories.md) · [FAQ](docs/faq.md) · [20-Dataset Benchmark](docs/benchmarks.md) · [Core API](docs/api_core.md) · [Full API](docs/API.md) · [R Package (`threadfinR`)](https://github.com/Reynold4k/threadfinR)

---

## What is Threadfin? (Plain English, zero jargon)

Paired single-cell or spatial RNA + V(D)J sequencing tells you two things for every cell or tissue spot: **(1) its gene-expression state** and **(2) which immune clone (family) it belongs to**. Yet standard pipelines analyse cells one by one, which breaks in four concrete ways:

1. **Giant clones hijack cell-level tests** — a 300-cell expanded clone gets 300 votes while a 2-cell clone gets 2, creating fake `P < 10⁻⁵⁰` results (**pseudoreplication**).
2. **Simple clone averages erase mixed ("bridging") clones** — a clone split 50% germinal-centre (GC) B cells and 50% plasma cells has the exact same average expression as a clone stuck in one middle transitional state.
3. **Most *in vivo* clones have only 2–5 cells** — tools requiring `≥ 10` cells per clone (like `Clonotrace`'s default) throw away **70%–98%** of real biological clones.
4. **Spatial V(D)J spots mix B/T cells with surrounding stroma** — raw Visium PCA learns stromal tissue background instead of clonal biology, and clones sharing spots create circular "spatial" correlations.

**Threadfin `v1.0.0`** puts **every clone with ≥ 2 cells** at the centre of representation, visualization, biological attribution, and statistical testing inside the `AnnData` / `Scanpy` ecosystem:

- **Receptor-blind & bystander-clean embeddings (`tf.pp`, `tf.sp.prepare_spatial_embedding`)**: automatically strips all immunoglobulin (`IG*`) and TCR (`TR*`) genes before PCA—and on spatial spots renormalizes strictly within lineage-intrinsic non-receptor panels so stromal bystander dilution disappears.
- **Hybrid empirical-Bayes clone profiles (`tf.tl.clone_profiles`, default `representation="hybrid"`)**: combines exact context-centred coordinates with **multi-scale Gaussian Orthogonal Random Fourier Features (ORF)** under two-way adaptive empirical-Bayes BLUP shrinkage. Retains **100% of clones ≥ 2 cells**, separates real bimodal bridging clones (`state_spread` & `bridging_score`), runs in **1.07 s median** (**61–2,400× faster** than competing tools), and achieves **0.998 seed stability**.
- **Open-box interpretability & branching trajectories (`tf.tl.explain_profiles`, `tf.tl.embed_clones`, `tf.tl.clone_pseudotime`)**: directly maps every clone axis back to non-IG driving genes and cell states (**> 92% linear explainability `R²`**), computes size-controlled clonal entropy (`tf.tl.clone_diversity`), and resolves branching differentiation paths with auto-tuned Clone UMAP and 2-D/3-D **FeatureMAP-GVA**.
- **First-class Spatial V(D)J biology (`tf.sp.run_spatial`)**: resolves dominant clones per spot, reconstructs H&E tissue microanatomy blind to spatial coordinates, validates physical organization via a **zero-shared-spot spatial co-localization test**, tracks **3-D serial-section clonal persistence**, and pinpoints **multi-compartment bridging clones**.
- **Honest sampling-aware statistics (`tf.tl.clonal_coherence`, `tf.tl.profile_association`, `tf.tl.find_programmes`)**: permutes clone labels strictly within libraries/sections (`strata_key`) and donor × clone-size bins, maintaining calibrated false-positive rates (`~0.06` vs `1.00` for cell-level tests).

New to clone-level analysis? Read **[Why Threadfin exists (`docs/background.md`)](docs/background.md)** first (5 min, everyday analogies, zero heavy math).

<p align="center">
  <img src="docs/_static/threadfin_workflow.png" width="100%" alt="Threadfin v1.0.0 architecture from single-cell and spatial V(D)J inputs through receptor-blind preprocessing, hybrid multi-scale ORF + exact mean BLUP clone profiles, clonal coherence testing, Clone UMAP / FeatureMAP-GVA maps, gene-level interpretability, and spatial tissue reconstruction.">
</p>

---

## Installation (30 seconds, CPU only, no GPU needed)

Works on **Linux, macOS, and Windows** with **Python 3.10–3.14**:

```bash
# Core package (simulated data, pre-called clone_id, Spatial V(D)J, T cells, barcodes, all tests)
pip install threadfin

# + Dandelion 0.5.x for paired heavy+light (BCR) or beta+alpha (TCR) clone calling from raw contigs
pip install "threadfin[dandelion]"

# Optional: add 2-D/3-D FeatureMAP-GVA layouts and scirpy MuData support
pip install "threadfin[dandelion,data,featuremap]"

# Bioconda
conda install -c conda-forge -c bioconda threadfin
```

**Using R (`Seurat` or `SingleCellExperiment`)?** Install the synchronized R package **[`Reynold4k/threadfinR` (`v1.0.0`)](https://github.com/Reynold4k/threadfinR)**—every number matches Python identically. See [docs/install.md](docs/install.md) for environment locks and troubleshooting.

---

## Quickstarts (copy, paste, run)

### 1. First run in ~1 minute (offline, zero downloads, zero optional extras)

```python
import threadfin as tf

# Built-in simulated repertoire with known ground truth
adata = tf.sim.simulate_repertoire(random_state=0)

result = tf.run(
    adata,
    donor_key="donor",
    sample_key="context",
    basis="X_pca",
    state_key="true_state",
    test=["true_programme"],
)

print(result.summary())                 # plain-English report of every test
result.plot("threadfin_overview.png")   # 4-panel overview figure
print(result.methods())                 # ready-to-paste Methods paragraph with versions

# Open the black box: explain what drives Clone PC1–PC3!
exp = tf.tl.explain_profiles(adata, state_key="true_state")
print("Linear explainability R²:", round(exp["linear_explainability_r2"], 3))
```

### 2. Your own single-cell scRNA + BCR/TCR data (10x Cell Ranger, AIRR, or Scirpy)

```python
import anndata as ad
import threadfin as tf

adata = ad.read_h5ad("b_cells.h5ad")    # raw UMI counts in adata.X (or pass counts_layer="counts")

result = tf.run(
    adata,
    bcr="filtered_contig_annotations.csv",   # omit if adata.obs["clone_id"] is already set
    donor_key="donor",                       # biological individual (mouse / patient)
    sample_key="donor",                      # nuisance context to centre on (never a tissue/gate you test!)
    strata_key="sample",                     # finest sequencing library/tube for coherence permutations
    state_key="cell_type",                   # optional RNA cell-type label (describes programmes only)
    test=["isotype", "antigen_binding"],     # optional held-out orthogonal labels to test at clone level
    n_jobs=8,
)

# Inspect top non-IG driving genes & top multi-compartment bridging clones
exp = tf.tl.explain_profiles(adata, state_key="cell_type")
tf.pl.profile_explanation(exp, axis="PC1", save="pc1_genes.png")
print(result.clones.sort_values("bridging_score", ascending=False).head())
```

### 3. Spatial V(D)J tissue analysis in 4 lines (`tf.sp`, Visium / 10-µm Slide-seq / SIRUP)

```python
import anndata as ad
import threadfin as tf

adata_sp = ad.read_h5ad("tonsil_spatial_vdj.h5ad")

sp_res = tf.sp.run_spatial(
    adata_sp,
    clone_key="clone_id",
    section_key="section",                   # serial tissue sections (never pass as donor_key!)
    coord_keys=("x_um", "y_um"),             # or obsm_spatial_key="spatial" for Visium
    gene_panel=b_intrinsic_non_ig_genes,     # removes stromal bystander mixing + IG genes
    compartment_key="he_zone",               # optional H&E histology zones for bridging-clone analysis
    n_jobs=8,
)

print("Spatial ICC:", sp_res["coherence"]["icc"], "P =", sp_res["coherence"]["p_value"])
print("Zero-shared-spot spatial rho:", sp_res["colocalization"]["rho"], "P =", sp_res["colocalization"]["p_value"])
print("3-D serial-section rho:", sp_res["cross_section"]["spearman_rho"])

tf.pl.spatial_clones(adata_sp, section_key="section", save="tissue_clone_pc1.png")
tf.pl.spatial_bridges(adata_sp, sp_res["bridges"], section_key="section", top_n=5, save="tissue_bridges.png")
```

<p align="center">
  <img src="docs/_static/tutorial_overview.png" width="760" alt="Four-panel overview figure generated by result.plot() showing the clone map, clonal coherence test, programme bootstrap stability, and programme cell-state composition.">
</p>

---

## Tutorial roadmap (01–09 — written for complete beginners)

| # | Tutorial | Data & time | What you will learn |
|---|---|---|---|
| — | [Background & Why Threadfin](docs/background.md) | 5 min read | Everyday analogies explaining pseudoreplication, bridging clones, BLUP shrinkage, and spatial spots |
| **01** | [Getting Started](docs/tutorials/01_getting_started.md) | Offline · ~1 min | Run `tf.run()` with known ground truth, read every line of `result.summary()`, save & reload |
| **02** | [Your Own Data](docs/tutorials/02_your_data.md) | Your 10x / AIRR files | Choosing `donor_key` / `sample_key` / `strata_key`, testing held-out labels, catching `sample_level=True` batch traps |
| **03** | [The Clone Map](docs/tutorials/03_clone_map.md) | Offline · ~1 min | How auto-tuned Clone UMAP avoids fake islands, scoring maps with `tl.map_quality`, what maps do/don't show |
| **04** | [Step by Step](docs/tutorials/04_step_by_step.md) | Offline · ~2 min | Calling individual `tf.pp`/`tf.tl`/`tf.pl` steps, custom embeddings (`X_scvi`), `hybrid` vs `kernel` vs `mean`, `gene_heritability` |
| **05** | [From GEO to Results (Notebook)](docs/tutorials/05_end_to_end_tutorial.ipynb) | Public GEO · ~5 min | Complete Jupyter notebook from raw GEO download & hashtag demux (`GSE287123`) to final figures |
| **06** | [Time, Tissue & Evolution](docs/tutorials/06_time_tissue_and_evolution.md) | Longitudinal / trees | `tl.clonal_memory`, `tl.export_lag` (SHM & days), within-clone mutation trees (`tl.lineage_heritability`), frozen cross-cohort models |
| **07** | [T Cells & Lineage Barcodes](docs/tutorials/07_tcells_barcodes_and_spatial.md) | CD8⁺ T / LARRY / CRISPR | Running Threadfin on scTCR + pMHC/CITE-seq (`scirpy`) and non-V(D)J lineage barcodes (`obs["clone_id"]`) |
| **08** | **[Spatial V(D)J Biology](docs/tutorials/08_spatial_vdj_biology.md)** *(new!)* | Visium / Slide-seq / SIRUP | Native `tf.sp` pipeline: spot dominance, bystander-clean renormalization, zero-shared-spot co-localization, 3-D persistence & tissue bridges |
| **09** | **[Interpretability & Trajectories](docs/tutorials/09_interpretability_and_trajectories.md)** *(new!)* | Offline / any repertoire | Non-IG driving genes (`tl.explain_profiles`), size-controlled entropy (`tl.clone_diversity`), 2-D/3-D FeatureMAP-GVA & geodesic pseudotime |

---

## Five simple rules so you never misread a clonal result

1. **Never throw away small clones (`min_cells=2`).** Empirical-Bayes BLUP shrinkage automatically down-weights noisy 2-cell clones; dropping clones by reliability or requiring `≥ 10` cells discards 70–98% of real *in vivo* repertoires.
2. **Never put a biological contrast inside `sample_key`.** When tissues, time points, or sort gates come from separate libraries, pass `sample_key="donor", strata_key="sample"` so biology stays intact while permutations respect library batch structure.
3. **In Spatial V(D)J, never pass `section_key` as `donor_key`.** Clones extend across adjacent 3-D serial slices—keep `donor_key="patient"` (or `None`) and pass `section_key="section"` to `tf.sp.run_spatial()`.
4. **Compute statistics in 30-D profile space, not from 2-D UMAP eye-balling.** Proximity on a clone map means shared transcriptional state distributions—not necessarily shared ancestry or differentiation direction without molecular clocks (CSR, SHM, or time).
5. **Validate with orthogonal non-RNA readouts.** Use RNA cell types to describe programmes, and validate biological claims with heavy-chain isotype, SHM, antigen binding, CITE-seq protein, H&E tissue microanatomy, or longitudinal follow-up.

---

## Benchmark & biological validation highlights (20 real datasets, zero simulated data)

Evaluated head-to-head across **20 real public cohorts** (14 scBCR datasets, 184k human CD8⁺ T-cell 50-pMHC + CITE-seq, 2 LARRY lineage-barcoded haematopoiesis datasets, and 3 real Spatial V(D)J tissues; **101 held-out non-RNA biological targets**):

| Method | Clean Runs | Clone Coverage (`≥2` cells) | Median Runtime (Max) | 101-Target Mean `R²` (`med ρ`) | Linear Explainability `R²` | Half Top-1 Re-ID | Spatial 10-µm Co-loc `ρ` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Threadfin` (`v1.0.0`)** | **20 / 20** | **100%** | **1.07 s** (`8.1 s`) | **0.208 (`0.398`)** | **0.923** | **59.2%** | **+0.373** |
| `Mean PCA` | 20 / 20 | 100% | 0.002 s (`0.02 s`) | 0.198 (`0.364`) | 1.000 | 65.0% | +0.154 |
| `CoNGA` (medoid) | 20 / 20 | 100% | 0.28 s (`2.97 s`) | 0.152 (`0.307`) | 0.755 | 55.3% | +0.063 |
| `clone2vec` (`min2`) | 20 / 20 | 100% | 64.8 s (`10.7 m`) | 0.177 (`0.310`) | 0.746 | 46.2% | +0.109 |
| `clone2vec` (`min3` def.) | 20 / 20 | 44.7% | 52.1 s (`5.6 m`) | 0.125 (`0.252`) | 0.777 | 48.7% | +0.064 |
| `Clonotrace 1.2.1` (`min2`) | 16 / 17 | 63.6% | 15.1 m (**101 h**) | 0.090 (`0.212`) | **0.000** *(no coords)* | — | +0.071 |
| `Clonotrace 1.2.1` (`min10` def.) | 11 / 14 | **8.6%** | 43.6 m (**28.8 h**) | 0.026 (`0.117`) | **0.000** *(no coords)* | — | −0.539 |
| `Benisse` (`min2`, BCR only) | 8 / 8 | 100% | 1.4 m (`11.0 m`) | −0.095 (`0.068`) | **0.000** *(no coords)* | — | N/A |

- **Real multi-compartment bridging clones (zero simulated data, features only without clone-size input)**: `Threadfin` detected real Follicle+Extrafollicular bridging clones in human tonsil spatial V(D)J (**AUROC `0.843`**, scalar `bridging_score` **`0.876`** vs `0.581` `clone2vec`, `0.560` `Mean PCA`), real GC+ASC bridging clones in mouse gut (**AUROC `0.942`**, `bridging_score` **`0.916`** vs `0.735` `clone2vec`), and real multi-compartment clones in human vaccine LN (**AUROC `0.959`** vs `0.822` `clone2vec`).
- **Calibrated null testing**: across 10 real multi-sample scBCR & spatial cohorts, Threadfin's within-sample permutation test held mean FPR at **`0.065`** (`0.00 / 0.00 / 0.05` on spatial tissues) versus **`1.00`** false-positive rate for cell-level ANOVA on 7/10 cohorts (mean `0.770`).

See **[docs/benchmarks.md](docs/benchmarks.md)** for full tables, multi-core scaling curves, and biological validation results across all 19 scBCR cohorts, 184k CD8⁺ T cells, and 3 spatial V(D)J platforms.

---

## Documentation & citation

- **Guides:** [Background](docs/background.md) · [Installation](docs/install.md) · [Reading Data](docs/reading_data.md) · [Tutorials 01–09](docs/tutorials/index.md) · [FAQ](docs/faq.md)
- **Reference:** [Core API](docs/api_core.md) · [Full API](docs/API.md) · [Benchmarks](docs/benchmarks.md) · [Methods & Equations](docs/METHODS.md) · [Ecosystem](docs/ecosystem.md) · [Compatibility](docs/COMPATIBILITY.md) · [Changelog](CHANGELOG.md)
- **R companion:** [`Reynold4k/threadfinR`](https://github.com/Reynold4k/threadfinR) (`v1.0.0`)

Cite `Threadfin` (`v1.0.0`) using [CITATION.cff](CITATION.cff) (Zenodo DOI [10.5281/zenodo.23824521](https://doi.org/10.5281/zenodo.23824521)) and cite the upstream tools you use ([docs/citing.md](docs/citing.md)); `result.methods()` prints exact versions and citations automatically. Released under the [MIT Licence](LICENSE).
