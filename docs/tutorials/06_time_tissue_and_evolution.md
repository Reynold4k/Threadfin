# Tutorial 06: Time, tissue, mutation trees, and cross-cohort transfer

Once you have clone profiles from a single snapshot, Threadfin lets you ask four deeper evolutionary and longitudinal questions:

1. **Clonal memory (`tl.clonal_memory`)**: Do clones sampled at two time points (or in two tissues) keep their transcriptional programme?
2. **Export lag (`tl.export_lag`)**: Inside the same clone, how far behind its own germinal-centre (GC) B cells is its exported antibody-secreting cell (ASC) or memory output—in SHM units or in days?
3. **Within-clone tree heritability (`tl.lineage_heritability`)**: Even *after* removing everything a clone shares, do sister cells that sit close together on a B-cell SHM mutation tree still share cell state?
4. **Frozen cross-cohort transfer (`pp.FrozenExpressionModel` & `StateDensityModel`)**: Project new cohorts or unseen donors onto a fixed expression and clone-profile space with zero leakage!

---

## 1. Clonal memory across time points or tissues (`tl.clonal_memory`)

Suppose you sampled lymph nodes and blood from the same donors at day 28, day 60, and day 110. Do clones keep a stable state across time points—beyond what you'd expect from two independent clones sampled in the same donor and time-point pair?

```python
import threadfin as tf

# Offline simulated 3-timepoint repertoire with planted clonal memory
adata = tf.sim.simulate_repertoire(n_clones=800, n_timepoints=3, memory=0.8, random_state=0)

result = tf.run(
    adata,
    donor_key="donor",
    sample_key="context",
    basis="X_pca",
    time_key="timepoint",          # triggers tl.clonal_memory automatically!
    random_state=0,
)

print(result.memory)
```

Or run `tl.clonal_memory` standalone on any multi-timepoint or multi-tissue `AnnData` (passing `order=["d0", "d7", "d28"]` for ordered time points, or `order=None` for unordered tissues like `["PP", "MLN", "LP"]`):

```python
mem = tf.tl.clonal_memory(
    adata,
    time_key="timepoint",
    order=None,           # or ["d28", "d60", "d110"]
    min_cells=1,          # min cells per clone in each time point/tissue
    n_null=500,
    random_state=0,
)
print(f"Memory index = {mem['memory_index']:.3f} (95% CI {mem['memory_index_ci']}, P = {mem['p_value']:.4f})")
tf.pl.memory(mem)
```

**How to read it:** Threadfin compares within-clone cosine/profile similarity across time points against a null that pairs **different clones from the exact same donor and exact same pair of time points**—so donor shifts and global time trends cannot fake clonal memory.

---

## 2. GC-to-output SHM and time lag (`tl.export_lag`)

Inside a clone that contains both **source cells** (e.g. GC B cells) and **exported output cells** (e.g. plasma cells or memory B cells), early-exported cells stopped mutating earlier than the GC sisters that stayed behind and kept acquiring SHM.

`tl.export_lag` measures the paired within-clone SHM difference (`output − GC`, so a **negative** value means exported output cells are less mutated than their GC sisters) across clones and—if you have multiple sampling days—converts that SHM lag into **days** via the empirical GC mutation clock:

```python
import numpy as np

# Requires adata.obs["mutation_frequency"] (computed via tf.tl.mutation_frequency(contigs))
# and a cell-state column (e.g. adata.obs["cell_type"])
lag = tf.tl.export_lag(
    adata,
    state_key="cell_type",
    source_states=["GC"],
    output_states=["PlasmaCell", "Plasmablast"],
    clone_key="clone_id",
    mutation_key="mutation_frequency",
    within=("donor", "timepoint"),   # compare GC and output cells from the SAME donor & day!
    time_key="day",                  # optional: converts SHM lag into days!
    isotype_key="isotype",
    switched_only=True,              # avoids comparing unswitched IgM cells to switched IgG ASCs
    donor_key="donor",
)
print("Median SHM lag (output - source):", lag["median_lag"], "CI:", lag["median_lag_ci"])
if np.isfinite(lag["median_lag_days"]):
    print("Estimated export lag (days):", lag["median_lag_days"], "CI:", lag["median_lag_days_ci"])
```

---

## 3. Within-clone lineage-tree heritability (`tl.lineage_heritability`)

Clone profiles compare **between** clones. What if you reconstructed B-cell phylogenetic trees inside clones (for example, with `Dowser` or `IgPhyML`) and want to ask: *after removing the clone mean and cell mutation depth, do closely related cells on the mutation tree still resemble each other in transcriptional state?*

Threadfin fits an exact restricted maximum likelihood (REML) mixed model with a **Freedman–Lane permutation test** (never trusting asymptotic LRT P values, which we proved inflate false positives under heavy-tailed single-cell residuals!):

```python
import numpy as np
import threadfin as tf

# 1) Build a LineageForest from per-cell clone IDs and pairwise mutation-tree distances
#    pairs: DataFrame with 0-based integer row indices `i`, `j` into `adata` and tree distance `d`
#    depth: root-to-tip mutation depth per cell (controlled as a fixed covariate!)
forest = tf.tl.lineage_forest(
    clones=adata.obs["clone_id"],
    pairs=tree_pairs_df,        # columns: i, j (0-based int indices), d (tree distance)
    blocks=adata.obs["sample"], # removes clone x sample intercepts automatically
    depth=adata.obs["shm"],     # controls fixed effect of mutation depth!
)

# 2) Test heritability (h^2) for a vector or matrix of cell traits y (e.g. PCs or module scores)
res = tf.tl.lineage_heritability(
    y=adata.obsm["X_threadfin"][:, :5],
    forest=forest,
    kernel="exponential",       # or "identical", "identical_mutated", "brownian"
    length_scale=2.0,           # mutation distance decay scale
    n_perm=999,
    random_state=0,
)
print(res)
print(res.table)

# 3) Always check power on a null result: what minimum h^2 could your trees have detected?
pwr = tf.phylo.lineage_power(forest, h2_grid=(0.0, 0.05, 0.1, 0.2), n_sim=100, random_state=0)
print(pwr)
```

> **Important statistical note:** Always report the Freedman–Lane permutation P value (`p_perm`) and clone/donor bootstrap CIs rather than asymptotic `p_lrt`.

---

## 4. Frozen reference transfer across cohorts and assays

When you want to compare a **new cohort**, **held-out test donor**, or **spatial V(D)J slide** against an existing reference atlas with **zero data leakage** (fixed gene list, fixed scaling, fixed PCA loadings):

### A. Frozen receptor-masked expression transfer (`pp.FrozenExpressionModel`)
```python
from threadfin.pp import FrozenExpressionModel

# 1) Align both cohorts to their shared gene universe before fitting
shared_genes = adata_reference.var_names.intersection(adata_query.var_names)
ref_shared = adata_reference[:, shared_genes].copy()
query_shared = adata_query[:, shared_genes].copy()

# 2) Fit strictly on reference cohort (strips IG/TCR genes automatically!)
expr_model = FrozenExpressionModel.fit(
    ref_shared,
    counts_layer=None,    # or "counts"
    n_top_genes=2000,
    n_comps=30,
    random_state=0,
)

# 3) Project any new cohort (or spatial spots) into the exact same 30-PC coordinates
X_ref = expr_model.transform(ref_shared)
X_query = expr_model.transform(query_shared)
adata_query.obsm["X_frozen"] = X_query

# 4) Profile clones in the shared frozen coordinates!
tf.tl.clone_profiles(adata_query, basis="X_frozen", clone_key="clone_id", context_key="donor")
```

### B. Fixed reference-atlas clone state densities (`StateDensityModel`)
To describe every clone's composition over fixed anatomical or transcriptional reference states (comparable across independent studies):

```python
import threadfin as tf

# Fit density regions once on a reference atlas
sdm = tf.StateDensityModel.fit(
    x=adata_reference.obsm["X_threadfin"],
    clone_ids=adata_reference.obs["clone_id"],
    contexts=adata_reference.obs["donor"],
    n_states=16,
    random_state=0,
)

# Project any query cohort onto those exact 16 reference state regions
dens = sdm.transform(
    x=adata_query.obsm["X_frozen"],
    clone_ids=adata_query.obs["clone_id"],
    contexts=adata_query.obs["donor"],
)
print(dens.proportions.head())   # Bayesian credible state-composition vector per clone!
```

See **[State Densities](../STATE_DENSITY.md)** for full details on credible intervals and cross-cohort comparisons.

## What next?

Ready to apply Threadfin to **CD8+ T cells (`scirpy`, pMHC, CITE-seq)**, **CRISPR/LARRY lineage barcodes**, or **spatial V(D)J (`spaclone`)**? Head to **[Tutorial 07](07_tcells_barcodes_and_spatial.md)**.
