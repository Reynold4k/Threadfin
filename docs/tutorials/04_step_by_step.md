# Tutorial 04: Step-by-step pipeline, custom embeddings, `kernel` vs `mean`, and gene heritability

`tf.run()` is simply a convenient wrapper around individual functions in `tf.pp`, `tf.tl`, and `tf.pl`. Calling each step yourself lets you:
- Plug in your own batch-corrected expression embedding (`X_scvi`, `X_pca_harmony`)
- Compare `representation="kernel"` (RFF Fréchet mean) vs `representation="mean"` (shrunken centroid)
- Extract continuous clone profile axes (`PC1`) and smooth gene gradients (`tl.landscape_genes`)
- Find which individual genes and gene sets are clonally heritable (`tl.gene_heritability`, `tl.geneset_heritability`)

---

## Step 1: Receptor-masked expression embedding (`tf.pp`)

On raw-count data, build the expression embedding without IG/TCR genes:

```python
import threadfin as tf

# On real raw-count data:
# tf.pp.prepare_embedding(adata, counts_layer=None, batch_key=None, n_top_genes=3000, n_comps=30,
#                         exclude_receptor_genes=True, key_added="X_threadfin", random_state=0)

# For this offline walkthrough we use simulated data (already has X_pca):
adata = tf.sim.simulate_repertoire(n_clones=600, random_state=0)
basis = "X_pca"   # use "X_threadfin" (or "X_scvi") on your real data
```

> **Using scVI or Harmony?** Always mask IG/TCR genes *before* training your embedding:
> ```python
> mask = tf.pp.ig_gene_mask(adata.var_names, constant=True, tr_genes=True)
> adata_masked = adata[:, ~mask].copy()
> ```

---

## Step 2: Build clone profiles (`kernel` vs `mean`)

```python
# 1) Default Gaussian kernel (RFF) profiles — preserves multi-state / bimodal mixtures
profiles_kernel = tf.tl.clone_profiles(
    adata,
    basis=basis,
    clone_key="clone_id",
    context_key="context",       # nuisance context subtracted before profiling
    donor_key="donor",
    representation="kernel",     # 256 random Fourier features -> 30 PCs
    n_features=256,
    n_components=30,
    min_cells=2,
    random_state=0,
)

# 2) Optional: lower-variance shrunken centroid-mean profiles (great for supervised prediction on unimodal axes)
adata_mean = adata.copy()
profiles_mean = tf.tl.clone_profiles(
    adata_mean,
    basis=basis,
    clone_key="clone_id",
    context_key="context",
    donor_key="donor",
    representation="mean",
    min_cells=2,
    random_state=0,
)

print("Kernel profiles shape:", adata.uns["threadfin"]["profiles"]["features"].shape)
print("Mean profiles shape:  ", adata_mean.uns["threadfin"]["profiles"]["features"].shape)
```

**Where do the actual profile numbers live?**
- `profiles_kernel` (DataFrame): per-clone summary metadata (`n_cells`, `reliability`, `donor`).
- `adata.uns["threadfin"]["profiles"]["features"]` (DataFrame, `n_clones × 30`): the 30-D clone profile matrix used for all downstream statistics, UMAP, and ML models!

---

## Step 3: Clonal coherence, programmes, and clone map

```python
# 1) Clonal coherence (ICC vs within-strata shuffled null)
coherence = tf.tl.clonal_coherence(adata, strata_key="context", n_perm=200, random_state=0)
print(f"ICC = {coherence['icc']:.3f} vs null {coherence['null_mean']:.3f} (P = {coherence['p_value']:.4f})")

# 2) Clonal programmes (Leiden + Gaussian split test + within-clone bootstrap stability)
programmes = tf.tl.find_programmes(adata, n_boot=30, random_state=0)
print(programmes)

# 3) Auto-tuned 2-D clone map
xy = tf.tl.embed_clones(adata, n_neighbors="auto", min_dist="auto", random_state=0)
print(xy.head())
```

---

## Step 4: Test held-out clone annotations (`profile_association` & `association_test`)

```python
# Profile-space R^2 vs donor x clone-size shuffled null (works even if there is only 1 programme!)
prof_res = tf.tl.profile_association(adata, "true_programme", n_perm=500, random_state=0)
print(f"Profile R^2 = {prof_res['r2']:.3f} (excess = {prof_res['excess_r2']:.3f}, P = {prof_res['p_value']:.4f})")

# Per-programme enrichment / rank tests (when >= 2 programmes exist)
prog_tests = tf.tl.association_test(adata, "true_programme", n_perm=500, random_state=0)
print(prog_tests)
```

---

## Step 5: Continuous clone gradients without discrete clusters

When your clones form a smooth continuum (for example, GC → plasma-cell progression, or light-zone → dark-zone division), extract **Profile PC1** directly from the 30-D profile matrix and test which genes vary smoothly across clones:

```python
import numpy as np
from scipy.stats import spearmanr

F = adata.uns["threadfin"]["profiles"]["features"]
pc1 = F.iloc[:, 0]   # first principal axis of shrunken clone profiles

# Example: correlate PC1 with a clone-level measurement (e.g. mean SHM or clone size)
clone_n = adata.uns["threadfin"]["profiles"]["clone_table"]["n_cells"].reindex(F.index)
rho, pval = spearmanr(pc1, clone_n)
print(f"PC1 vs clone size: rho = {rho:+.3f}, P = {pval:.3g}")
```

On real expression matrices (with log-normalized genes in `adata.layers["log_norm"]` or `adata.X`), identify genes varying smoothly across the clone landscape or distinguishing programmes:

```python
# Smooth gene gradients across the clone neighbour graph (works with 1 programme / continua!)
# grad_genes = tf.tl.landscape_genes(adata, layer="log_norm", n_top=50)

# Marker genes comparing programmes (optionally restricted to ONE cell type via state_key & state!)
# prog_genes = tf.tl.programme_markers(adata, layer="log_norm", state_key="cell_type", state="Plasmablast")
```

---

## Step 6: Per-gene and gene-set clonal heritability (`tl.gene_heritability`)

Which individual genes—or immune pathways—are stably inherited across sister cells of the same clone (above donor/sample effects)?

```python
# On real gene-expression AnnData (strips IG/TR genes by default):
# gene_h2 = tf.tl.gene_heritability(
#     adata,
#     context_key="donor",
#     strata_key="sample",
#     layer="log_norm",
#     n_perm=100,
#     random_state=0,
# )
# print(gene_h2.sort_values("excess_icc", ascending=False).head(15))
#
# # Test whether curated gene sets are enriched for high clonal ICC (expression-matched bins)
# gene_sets = {
#     "gc_dark_zone": ["CXCR4", "MKI67", "TOP2A", "AICDA"],
#     "plasma_cell":  ["PRDM1", "XBP1", "IRF4", "MZB1", "SDC1"],
# }
# gs_res = tf.tl.geneset_heritability(gene_h2, gene_sets, seed=0)
# print(gs_res)
```

---

## Step 7: Quick map of specialized analyses beyond `tf.run()`

| Biological question | Threadfin function(s) | Where to learn more |
|---|---|---|
| Do clones keep their transcriptional state across time points or tissues? | `tf.tl.clonal_memory()` | [Tutorial 06 §1](06_time_tissue_and_evolution.md#1-clonal-memory-across-time-points-or-tissues-tlclonal_memory) |
| How much less mutated (or how many days behind) is a clone's ASC output vs its GC cells? | `tf.tl.export_lag()` | [Tutorial 06 §2](06_time_tissue_and_evolution.md#2-gc-to-output-shm-and-time-lag-tlexport_lag) |
| Inside a clone, do close relatives on the SHM lineage tree share cell state? | `tf.tl.lineage_forest()`, `tf.tl.lineage_heritability()`, `tf.phylo.lineage_power()` | [Tutorial 06 §3](06_time_tissue_and_evolution.md#3-within-clone-lineage-tree-heritability-tllineage_heritability) |
| Compare clones across two cohorts (or predict unseen donors) on a fixed reference? | `tf.pp.FrozenExpressionModel`, `tf.StateDensityModel` | [Tutorial 06 §4](06_time_tissue_and_evolution.md#4-frozen-reference-transfer-across-cohorts-and-assays) |
| Analyse CD8+ T cells (`scirpy`, pMHC, CITE-seq), lineage barcodes, or spatial V(D)J? | `bcr=mdata`, `obs["clone_id"]`, `spaclone` | [Tutorial 07](07_tcells_barcodes_and_spatial.md) |
