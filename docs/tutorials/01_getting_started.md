# Tutorial 01: Getting started (1 minute, offline)

This tutorial runs a full **Threadfin** analysis on a simulated immune repertoire with **no downloads and no optional packages**. Because the data are simulated, we know the true clonal programmes and can verify every single number Threadfin returns.

---

## Step 1: Create a simulated repertoire

```python
import threadfin as tf

adata = tf.sim.simulate_repertoire(random_state=0)
print(adata)
print(adata.obs[["donor", "context", "clone_id", "true_state", "true_programme"]].head())
```

What is inside `adata`?
- **Cells grouped into clones** (`clone_id`) across **4 donors** (`donor`), each sampled across **3 libraries** (`context`).
- Each clone follows one of **4 true clonal programmes** (`true_programme`) that govern how its cells spread across **6 cell states** (`true_state`).
- Most clones have only 2–5 cells, just like real *in vivo* immune repertoires.
- Expression coordinates already sit in `adata.obsm["X_pca"]`, so we don't need raw counts or Dandelion here.

---

## Step 2: Run the complete analysis in one call

```python
result = tf.run(
    adata,
    donor_key="donor",          # biological individual
    sample_key="context",       # nuisance library to centre on (and permute within)
    basis="X_pca",              # use existing embedding (omit on real raw-count data)
    state_key="true_state",     # optional cell-type label used ONLY to describe programmes
    test=["true_programme"],    # optional held-out label to test against clone profiles
    random_state=0,
)
```

> **Notice what Threadfin never uses to build profiles:** `state_key` and `test` are strictly **held out** when computing clone profiles and the clone map. They are used only afterwards to describe and test the profiles.

---

## Step 3: Read the plain-English report

```python
print(result.summary())
```

Look at the four blocks printed by `result.summary()` (stored on `result` as DataFrames for `clones`, `programmes`, and `tests[label]`, and dicts for `coherence` and `profile_tests`):

### 1. Clonal coherence (`result.coherence`)
```python
print(result.coherence)
```
- **`icc`**: fraction of expression variance explained by clone identity ($\tau^2 / (\tau^2 + \sigma^2)$).
- **`null_mean`**: ICC when clone labels are shuffled **within each sample/library**. That tells you how much apparent clonal clustering comes purely from sample composition.
- **`excess`**: `icc - null_mean` (the true biological signal above sample composition).
- **`p_value`**: one-sided permutation P value. If `p_value >= 0.05`, cells of the same clone are no more similar than random cells from the same library—stop and check your data before interpreting clusters!

### 2. The clone table (`result.clones`)
```python
print(result.clones[["n_cells", "reliability", "x", "y", "clone_programme", "confidence"]].head())
```
Every row is **one clone with ≥ 2 cells**:
- **`n_cells`**: number of cells sampled from that clone.
- **`reliability`**: expected squared correlation between the estimated and true clone profile. **Do not filter out low-reliability clones**—BLUP shrinkage already scales down noisy 2-cell clones automatically.
- **`x`, `y`**: 2-D coordinates on the auto-tuned clone map.
- **`clone_programme`** and **`confidence`**: assigned programme ID and assignment confidence.

### 3. Clonal programmes & stability (`result.programmes`)
```python
print(result.programmes)
```
Look straight at the **`stability`** column (mean bootstrap Jaccard index across resamples of cells within clones):
- **`≥ 0.75`**: stable, reproducible programme—safe to interpret as a group.
- **`0.60 – 0.75`**: borderline / fuzzy boundary—treat as part of a gradient.
- **`< 0.60`**: unstable—**do not interpret as a separate cluster**. Look for continuous variation instead (`tl.landscape_genes` or profile PC1).

### 4. Profile association & per-programme tests (`result.profile_tests`, `result.tests`)
```python
print(result.profile_tests)
print(result.tests["true_programme"])
```
- **`result.profile_tests`**: tests whether `true_programme` explains variance in **30-D clone profile space** (`r2`, `null_mean`, `excess_r2`, `p_value`), permuting labels strictly among clones of the **same donor and similar clone size**. This works even when Threadfin finds only 1 programme (a continuum)!
- **`result.tests["true_programme"]`**: per-programme enrichment / rank tests with Benjamini–Hochberg FDR.

---

## Step 4: Plot the four-panel overview

```python
result.plot("threadfin_overview.png")
```

This creates a single four-panel figure showing:
- **(a) Clone map**: one point per clone (area scales with clone size), coloured by programme.
- **(b) Clonal coherence**: observed ICC vs the within-sample shuffled null histogram.
- **(c) Programme stability**: bootstrap Jaccard index per programme (dashed line at `0.75`).
- **(d) Programme state composition**: mean cell-state makeup of each programme (if `state_key` was given).

You can also colour the clone map by any clone-level column:

```python
tf.pl.clone_map(adata, color="n_cells")
```

---

## Step 5: Verify against ground truth (simulated data only)

```python
import pandas as pd

true_prog = tf.tl.clone_labels(adata, "true_programme")
print(pd.crosstab(true_prog.reindex(result.clones.index), result.clones["clone_programme"]))
```

Notice how cleanly Threadfin's unsupervised programmes match the planted ground-truth programmes—even though most clones have only 2–5 cells!

---

## Step 6: Generate a Methods paragraph, save, and reload

```python
# Ready-to-paste Methods paragraph with exact settings and package versions
print(result.methods())

# Export clone table for downstream modelling or R
result.clones.to_csv("clones.csv")

# Save everything inside the AnnData (.h5ad) and reload later
adata.write_h5ad("threadfin_sim.h5ad")

import anndata as ad
adata_reloaded = ad.read_h5ad("threadfin_sim.h5ad")
result_reloaded = tf.ThreadfinResult.from_adata(adata_reloaded)
print(result_reloaded.summary())
```

## What next?

- Ready to run on your own 10x or AIRR dataset? Go to **[Tutorial 02: Your Own Data](02_your_data.md)**.
- Want to understand why clone-level analysis beats cell-level tests? Read **[Background](../background.md)**.
