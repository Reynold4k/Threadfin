# Core API cheat sheet (`threadfin v1.0.0`)

A one-page quick reference to the functions you actually use day to day. For every parameter and docstring across all modules, see the auto-generated [Full API Reference](API.md).

---

## 1. One-call entry points (single-cell & spatial)

| Function | What it does |
|---|---|
| `tf.run(adata, bcr=..., donor_key=..., sample_key=...)` | Complete single-cell pipeline (clones → receptor-masked PCA → hybrid BLUP clone profiles → coherence → clone map → programmes → optional label tests) returning a `ThreadfinResult`. |
| `tf.sp.run_spatial(adata, clone_key=..., section_key=...)` | Complete spatial V(D)J pipeline (dominant clones → lineage-intrinsic embedding → hybrid profiles → section-stratified coherence → zero-shared-spot spatial co-localization → 3-D persistence & tissue bridges). |
| `result.summary()` / `result.plot(path)` / `result.methods()` | Plain-English report, 4-panel overview figure, and ready-to-paste Methods paragraph with exact versions. |
| `tf.ThreadfinResult.from_adata(adata)` | Rebuilds a `ThreadfinResult` cleanly after reloading a saved `.h5ad` file. |

## 2. Reading data & calling clones

| Function | What it does |
|---|---|
| `tf.read_contigs(bcr, obs_names=None)` | Reads 10x Cell Ranger `.csv`, AIRR `.tsv`, or `scirpy` `AnnData`/`MuData` into a contig-level table (one row per chain). |
| `tf.read_bcr(path, barcode_prefix=...)` | Reads a 10x `.csv` or AIRR `.tsv` into a **per-cell** summary table indexed by barcode. |
| `tf.tl.define_clones_dandelion(contigs, donor_key=...)` | Deterministic paired heavy+light (BCR) or beta+alpha (TCR) clones within donors (`PYTHONHASHSEED=0`). |
| `tf.tl.mutation_frequency(contigs)` | V-region somatic hypermutation (`1 - v_identity`) from germline alignments. |
| `tf.tl.clone_labels(adata, col)` | Aggregates a cell-level `obs` column to one clone-level summary value per clone. |

## 3. Preprocessing & cross-cohort transfer (`tf.pp`, `StateDensityModel`)

| Function / Class | What it does |
|---|---|
| `tf.pp.ig_gene_mask(var_names, constant=True, tr_genes=True)` | Boolean mask flagging all human/mouse IG and TCR V/D/J/C genes. |
| `tf.pp.prepare_embedding(adata, batch_key=...)` | Normalizes raw counts, strips IG/TR genes, selects 3,000 HVGs, computes 30 PCs (`X_threadfin`). |
| `tf.pp.FrozenExpressionModel.fit(ref).transform(query)` | Freezes HVG/PCA loadings on a reference atlas and projects a new cohort or spatial tissue without refitting. |
| `tf.StateDensityModel.fit(...).transform(...)` | Maps clones onto fixed reference-atlas density regions for cross-cohort composition comparison. |

## 4. Core clone profiling, coherence, maps & tests (`tf.tl`)

| Function | What it does |
|---|---|
| `tf.tl.clone_profiles(adata, representation="hybrid")` | Context-centred, BLUP-shrunk clone profiles (`"hybrid"` exact mean + multi-scale ORF default in v1.0, `"kernel"`, or `"mean"`), plus `state_spread` & `bridging_score`. |
| `tf.tl.clonal_coherence(adata, strata_key=...)` | Fast vectorized clonal ICC vs within-strata shuffled null. |
| `tf.tl.embed_clones(adata, method="umap")` | Auto-tuned connected 2-D Clone UMAP (`"umap"`) or 2-D/3-D FeatureMAP (`"featuremap_gex"`, `"featuremap_gva"`). |
| `tf.tl.map_quality(features, xy)` | Scores any 2-D clone map on connectivity, local kNN preservation, and global distance fidelity. |
| `tf.tl.find_programmes(adata)` | Parallelized Gaussian-split-tested Leiden clustering + within-clone bootstrap Jaccard stability. |
| `tf.tl.profile_association(adata, label_key)` | Ultra-fast BLAS-batched permutation test of profile variance (`R²`) vs donor × clone-size null. |
| `tf.tl.association_test(adata, label_key)` | Per-programme odds ratios / rank shifts for held-out labels (BH FDR). |

## 5. Interpretability, diversity & branching trajectories (`tf.tl`)

| Function | What it does |
|---|---|
| `tf.tl.explain_profiles(adata, state_key=...)` | Maps each clone profile PC directly back to non-IG driving genes, cell-state correlations, variance share, and 5-fold CV linear explainability `R²`. |
| `tf.tl.clone_diversity(adata, state_key=..., rarefy_n=5)` | Per-clone Shannon state entropy with optional fixed-size rarefaction controlling for clone size. |
| `tf.tl.compare_representations(adata, target_key)` | Side-by-side leave-one-out kNN `R²` & `ρ` benchmark of `hybrid`, `kernel`, and `mean` on your own target. |
| `tf.tl.embed_featuremap(adata, method="gva", n_components=3)` | 2-D or 3-D FeatureMAP-GEX / FeatureMAP-GVA embedding for branching clonal continuums. |
| `tf.tl.clone_pseudotime(adata, root_mask=..., basis="profiles")` | Normalized `[0, 1]` Dijkstra geodesic pseudotime along a clone manifold. |
| `tf.tl.branch_dynamics(adata, pseudotime_key, targets)` | Binned mean ± 95% bootstrap CI curves + raw and donor-demeaned Spearman statistics along branches. |

## 6. Spatial V(D)J biology (`tf.sp`)

| Function | What it does |
|---|---|
| `tf.sp.assign_dominant_clones(adata, receptor_df)` | Resolves multi-clone capture per spot by dominant UMI/read count and records spot clonal purity. |
| `tf.sp.prepare_spatial_embedding(adata, gene_panel=...)` | Strips IG/TR genes and renormalizes spots within a lineage-intrinsic panel to eliminate stromal bystander mixing. |
| `tf.sp.spatial_colocalization(adata, coord_keys=..., section_key=...)` | Zero-shared-spot physical kNN permutation test verifying spatial neighbourhood coherence without spot-sharing circularity. |
| `tf.sp.cross_section_persistence(adata, section_key=...)` | Independent per-slice fitting across serial tissue sections to test 3-D clonal state persistence. |
| `tf.sp.spatial_bridges(adata, compartment_key=...)` | Identifies multi-compartment bridging clones spanning ≥ 2 anatomical niches (e.g. Follicle + Extrafollicular). |

## 7. Time, tissue, heritability & lineage trees (`tf.tl`, `tf.phylo`)

| Function | What it does |
|---|---|
| `tf.tl.clonal_memory(adata, time_key=...)` | Tests whether clones maintain transcriptional state across visits or tissues (donor × pair null). |
| `tf.tl.export_lag(adata, state_key=..., source_states=..., output_states=...)` | Measures how far behind its own GC cells a clone's ASC/memory output lags in SHM (or days). |
| `tf.tl.gene_heritability(adata)` / `tf.tl.geneset_heritability(...)` | Per-gene clonal ICC and expression-matched gene-set enrichment. |
| `tf.tl.lineage_forest(...)` + `tf.tl.lineage_heritability(...)` | Within-clone phylogenetic mixed-model heritability (`h²`, Freedman-Lane permutation) & power calibration (`phylo.lineage_power`). |

## 8. Publication figures (`tf.pl`) & simulation (`tf.sim`)

| Function | What it does |
|---|---|
| `tf.pl.overview` / `clone_map` / `coherence` / `stability` / `programme_composition` / `association` / `memory` / `label_effects` / `heritability` | Publication-ready single-cell clonal panels. |
| `tf.pl.spatial_clones` / `tf.pl.spatial_bridges` | Physical tissue overlays of clone axes and multi-compartment bridging clones. |
| `tf.pl.profile_explanation` / `tf.pl.trajectory_curve` | Diverging driving-gene bars for clone axes and binned pseudotime trajectory curves with 95% CIs. |
| `tf.sim.simulate_repertoire(scenario="default")` | Offline simulated repertoire with known ground truth for testing and learning. |
