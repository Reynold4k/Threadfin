# Tutorial 09: Feature interpretability, clone diversity, and branching trajectories

> **Who is this tutorial for?** Anyone who wants to **open the black box**—turning clone embeddings into exact driving genes, cell-state correlations, size-controlled clonal multipotency scores, and smooth branching trajectories (Clone UMAP or 2-D / 3-D FeatureMAP-GVA) that track class switching, somatic hypermutation, or effector maturation.

---

## 1. Why interpretability matters (and why Threadfin beats black-box clone tools)

Many clone-embedding methods act like a **black box**:
- **Neural skip-gram / autoencoder embeddings** (such as `clone2vec`) learn opaque latent dimensions that shift across random seeds and cannot be traced linearly back to expression axes.
- **Distance-matrix methods** (such as `Clonotrace`) output only a clone-by-clone pairwise distance table—with **no clone coordinates at all**, making feature attribution or direct biological modelling impossible.

By contrast, **Threadfin v1.0.0 (`representation="hybrid"`)** builds every clone profile directly from variance-decomposed, receptor-blind expression coordinates plus multi-scale Orthogonal Random Fourier Features. Across 20 real datasets, **> 92% of Threadfin's top clone profile variance is linearly explainable** from receptor-blind gene expression PCs—while still separating bimodal multi-state bridging clones!

---

## 2. Explaining your clone axes in 3 lines (`tf.tl.explain_profiles`)

Let's start with a quick runnable offline example (or run directly on your own `adata` after `tf.run()` or `tf.tl.clone_profiles()`):

```python
import threadfin as tf

# 1. Run Threadfin on any repertoire (here: built-in simulated repertoire)
adata = tf.sim.simulate_repertoire(n_clones=600, random_state=0)
res = tf.run(
    adata,
    donor_key="donor",
    sample_key="context",
    basis="X_pca",
    state_key="true_state",
    map_n_neighbors=15,
    map_min_dist=0.5,
    random_state=0,
)

# 2. Explain what the top 3 clone profile axes mean biologically!
exp = tf.tl.explain_profiles(
    adata,
    n_axes=3,
    state_key="true_state",   # optional: correlate each axis with cell-state fractions
    top_genes=10,             # top positive & negative non-IG/TR genes per axis
)

print("Overall 5-fold CV linear explainability R²:", round(exp["linear_explainability_r2"], 3))
print(exp["axis_summary"])
print(exp["state_correlations"])
print(exp["top_genes"].head(10))
```

### Plot the top driving genes for any clone axis

```python
# Diverging bar chart of top positively & negatively driving non-receptor genes on PC1
tf.pl.profile_explanation(exp, axis="PC1", top_n=8, save="pc1_top_genes.png")
```

### What does each output table tell you?

| Key in `exp` | Plain-English meaning |
|---|---|
| `exp["linear_explainability_r2"]` | How faithfully the clone axes reflect receptor-blind expression PCs (5-fold cross-validated Ridge `R²`; typically `0.85–0.96` in Threadfin v1.0.0 vs `~0.60–0.75` for black-box neural embeddings). |
| `exp["axis_summary"]` | Variance share and linear explainability `R²` of each clone principal axis (`PC1`, `PC2`, `PC3`, ...). |
| `exp["top_genes"]` | Ranked non-IG/TR genes positively and negatively correlated (clone-level Spearman `ρ`) with each clone axis—receptor genes are stripped automatically so you see pure biological state drivers (e.g. `BCL6`/`AICDA`/`MKI67` vs `PRDM1`/`XBP1`/`JCHAIN`). |
| `exp["state_correlations"]` | Correlation of each cell-state fraction per clone with every clone axis. |

---

## 3. Measuring clonal multipotency & bridging clones (`state_spread`, `clone_diversity`)

Suppose you want to know **which clones are locked into one cell state** versus **which clones span multiple states** (for example, a germinal-centre clone actively exporting plasma cells or memory B cells).

Threadfin v1.0.0 gives you **two complementary metrics**:

### A. Continuous transcriptional spread (computed automatically by `clone_profiles`!)
Every call to `tf.tl.clone_profiles()` (or `tf.run()`) automatically adds two columns to `result.clones`:
- **`state_spread`**: unbiased within-clone RMS distance in context-centred expression space (works without any cell-type labels!).
- **`bridging_score`**: ratio of `state_spread` to the cohort's pooled transcriptional dispersion. Values `> 1.0` flag clones whose sister cells span widely separated transcriptional compartments!

```python
top_bridging = res.clones.sort_values("bridging_score", ascending=False)
print(top_bridging[["n_cells", "reliability", "state_spread", "bridging_score"]].head(10))
```

### B. Size-controlled Shannon state entropy (`tf.tl.clone_diversity`)
Raw entropy increases with clone size (a 50-cell clone can sample more cell types than a 3-cell clone just by chance). Setting **`rarefy_n=5`** randomly subsamples 5 cells per clone 200 times and averages the Shannon entropy—giving an exact **size-controlled multipotency score**:

```python
# Raw + size-controlled rarefied Shannon entropy across cell states
ent_raw = tf.tl.clone_diversity(adata, state_key="true_state", key_added="state_entropy")
ent_rar = tf.tl.clone_diversity(
    adata,
    state_key="true_state",
    rarefy_n=5,               # downsample every clone >= 5 cells to exactly 5 cells
    n_resamples=200,
    key_added="state_entropy_rarefied5",
)
print(res.clones[["n_cells", "state_spread", "bridging_score"]].join(ent_rar).dropna().head())
```

---

## 4. Comparing `hybrid` vs `kernel` vs `mean` on your own biological target

Not sure whether Threadfin's default **`hybrid`** representation outperforms legacy **`kernel`** or simple **`mean`** on *your* specific dataset and biological readout (e.g. antigen binding, SHM, isotype, or surface protein)? Let Threadfin benchmark all three for you in one line using strict 5-fold cross-validation:

```python
# Compare on any numeric cell-level readout in adata.obs (e.g. mutation_frequency, csr_rank, or a 0/1 binary indicator)
adata.obs["is_state_s1"] = (adata.obs["true_state"] == adata.obs["true_state"].iloc[0]).astype(float)
cmp = tf.tl.compare_representations(adata, "is_state_s1")
print(cmp)
```

---

## 5. Branching clone trajectories: FeatureMAP-GVA & Geodesic Pseudotime

In real immune responses (like human influenza vaccination PBMC or mouse germinal-centre vs extrafollicular responses in Manuscript Figure 5), clones do not always form separate blobs—they often form **branching differentiation trees** (e.g. Naive trunk → IgM⁺ memory branch, Switched memory branch, and Day-7 plasmablast branch).

Threadfin v1.0.0 integrates **2-D and 3-D FeatureMAP-GVA** (and **FeatureMAP-GEX**) plus **Dijkstra geodesic clone pseudotime** and **donor-demeaned branch dynamics**:

### Step 1: Embed clones in 2-D or 3-D FeatureMAP-GVA
*(Requires the optional `featuremap` extra: `pip install "threadfin[featuremap]"` — or fall back seamlessly to `basis="umap"` or `basis="profiles"` without installing FeatureMAP!)*

```python
# Option A: 2-D or 3-D FeatureMAP-GVA branching layout (if featuremap is installed)
# tf.tl.embed_clones(adata, method="featuremap_gva", n_components=3, random_state=0)

# Option B: Geodesic pseudotime works directly on 30-D profiles OR Clone UMAP (zero extra installs!)
clones = adata.uns["threadfin"]["profiles"]["clone_table"]

# Pick your biological starting clones (e.g. unswitched naive/TCL1A+ clones, or here: smallest PC1)
root_mask = clones.index.isin(clones.nsmallest(15, "x").index)

# Compute shortest-path Dijkstra geodesic pseudotime (0 = root, 1 = furthest differentiated tip)
pt = tf.tl.clone_pseudotime(
    adata,
    root_mask=root_mask,
    basis="profiles",         # or "umap", "featuremap_gva", "featuremap_gva_3d"
    k=15,
    key_added="geodesic_pseudotime",
)
```

### Step 2: Summarize biological trajectories along pseudotime (mean ± 95% bootstrap CI)

```python
# Attach any clone-level biological measurement (e.g. SHM, CSR rank, ELISA, or here: state_spread)
dyn = tf.tl.branch_dynamics(
    adata,
    pseudotime_key="geodesic_pseudotime",
    targets=["state_spread", "reliability"],
    branch_key="clone_programme",   # optional: summarize each branch/programme separately!
    donor_key="donor",              # automatically computes BOTH raw and donor-demeaned Spearman rho!
    n_bins=8,
    n_boot=500,
)

print(dyn["stats"])   # raw & donor-demeaned Spearman rho and P values per branch!

# Plot binned trend curves with 95% bootstrap confidence bands
tf.pl.trajectory_curve(dyn, target="state_spread", save="trajectory_curve.png")
```

---

## 6. Quick decision cheat sheet

| Question you are asking | Function to call |
|---|---|
| *"Which non-IG genes drive Clone PC1 and PC2?"* | `exp = tf.tl.explain_profiles(adata, state_key=...)` + `tf.pl.profile_explanation(exp)` |
| *"Which clones bridge multiple compartments/states?"* | Sort `result.clones` by `bridging_score` / `state_spread`, or run `tf.tl.clone_diversity(..., rarefy_n=5)` |
| *"Should I use `hybrid`, `kernel`, or `mean` on my dataset?"* | `tf.tl.compare_representations(adata, target=...)` |
| *"How do SHM, CSR, or antigen binding evolve along clonal branches?"* | `tf.tl.clone_pseudotime(...)` → `tf.tl.branch_dynamics(...)` → `tf.pl.trajectory_curve(...)` |
| *"How do I map clones into physical H&E spatial tissue?"* | **[Tutorial 08: Spatial V(D)J Biology](08_spatial_vdj_biology.md)** (`tf.sp.run_spatial`) |
