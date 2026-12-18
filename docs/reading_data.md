# Reading your data

Threadfin needs two linked inputs for the **same cells**:
1. **Expression data** in an `AnnData` object (`adata`): raw UMI counts in `adata.X` (or in `adata.layers["counts"]`), or a precomputed receptor-masked embedding in `adata.obsm[...]`.
2. **Clone identity**: either a receptor contig table (`bcr=...`) so Threadfin calls clones for you, **or** an existing `adata.obs["clone_id"]` column.

This reference shows how to load every common input format cleanly.

---

## 1. Expression matrix checklist (30-second check)

Before calling `tf.run()`, check these four things on your `AnnData`:

```python
import numpy as np
import threadfin as tf

# 1) Keep only the immune lineage you are analysing (e.g. all B cells + plasma cells/plasmablasts)
#    Do NOT drop plasma cells if you want to see GC -> plasma-cell clonal bridges!
print("Shape:", adata.shape)

# 2) Check raw counts: max should be an integer UMI count (e.g. > 50), not log-normalized (< 15)
X_sample = adata.X[:100].toarray() if hasattr(adata.X, "toarray") else adata.X[:100]
print("Max value in adata.X:", float(np.max(X_sample)), "| Has counts layer:", "counts" in adata.layers)

# 3) Check gene names are symbols (IGHG1, TRBC2), NOT Ensembl IDs (ENSG00000...)
print("First 5 var_names:", list(adata.var_names[:5]))
print("Recognised IG+TR genes:", int(tf.pp.ig_gene_mask(adata.var_names, constant=True, tr_genes=True).sum()))

# 4) Check donor & sample metadata columns have no missing values
print(adata.obs[["donor", "sample"]].isna().sum())
```

> **Important if your `adata.var_names` are Ensembl IDs:** convert them to gene symbols first so Threadfin can recognize and remove IG/TCR genes:
> ```python
> adata.var_names = adata.var["gene_symbols"].astype(str)
> adata.var_names_make_unique()
> ```

> **Important if `adata.X` is already log-normalized:** keep raw counts in `adata.layers["counts"]` and pass `counts_layer="counts"` to `tf.run(...)`.

---

## 2. Receptor contig formats (`bcr=...`)

### A. Single 10x Genomics Cell Ranger VDJ file
Works for both **BCR** and **TCR** (`filtered_contig_annotations.csv` or `all_contig_annotations.csv`):

```python
result = tf.run(
    adata,
    bcr="filtered_contig_annotations.csv",
    donor_key="donor",
    sample_key="sample",
)
```

### B. Multiple 10x samples (matching cell barcode prefixes!)
When you concatenate several 10x libraries into one `AnnData`, barcodes like `AAACCTGAGAAACCAT-1` repeat across libraries and get prefixed (for example `sample1_AAACCTGAGAAACCAT-1`). Make sure your contig table's `cell_id` uses the **exact same prefix** as `adata.obs_names`:

```python
import pandas as pd
import threadfin as tf

tables = []
for sample_name, csv_path in [
    ("S1", "S1/filtered_contig_annotations.csv"),
    ("S2", "S2/filtered_contig_annotations.csv"),
]:
    df = tf.read_contigs(csv_path)
    df["cell_id"] = f"{sample_name}_" + df["cell_id"].astype(str)
    tables.append(df)

contigs = pd.concat(tables, ignore_index=True)

# Sanity check: how many adata cells match the contig table?
overlap = adata.obs_names.isin(contigs["cell_id"]).sum()
print(f"Matched {overlap:,} / {adata.n_obs:,} cells ({100 * overlap / adata.n_obs:.1f}%)")

result = tf.run(adata, bcr=contigs, donor_key="donor", sample_key="sample")
```

*(If your barcodes have a suffix like `-S1` instead of a prefix, append it directly: `df["cell_id"] = df["cell_id"].astype(str) + "-S1"`. Note: `tf.read_contigs()` returns one row per receptor chain for clone calling; `tf.read_bcr(path, barcode_prefix=...)` returns a **per-cell** summary table useful for attaching heavy-chain V/D/J/C metadata onto `adata.obs`, not for `bcr=`.)*

### C. AIRR TSV files (`Change-O`, `Immcantation`, `IgBLAST`, `TRUST4`, `MiXCR`)
Pass the `.tsv` / `.tsv.gz` path or DataFrame directly—Threadfin recognizes standard AIRR column names (`cell_id`, `locus`, `v_call`, `j_call`, `junction_aa`, `productive`, `c_call`):

```python
result = tf.run(adata, bcr="airr_rearrangement.tsv.gz", donor_key="donor", sample_key="sample")
```

### D. `Scirpy` `AnnData` or `MuData` (`.h5mu`)
Pass a `scirpy` object directly as `bcr=`:

```python
import mudata as md
import threadfin as tf

mdata = md.read_h5mu("tcells_scirpy.h5mu")
result = tf.run(mdata["gex"], bcr=mdata, donor_key="donor", sample_key="sample")
```

### E. Already have clone IDs? (`Dandelion`, `Change-O`, `scRepertoire`, CRISPR/LARRY barcodes)
Just put clone IDs in `adata.obs["clone_id"]` (with `NaN` or missing for cells without a clone) and **omit `bcr=`**—no `Dandelion` installation needed!

```python
# IMPORTANT: prefix clone IDs with donor so two donors never collide on clone "1"
adata.obs["clone_id"] = (
    adata.obs["donor"].astype(str) + "|" + adata.obs["raw_clone_id"].astype(str)
).where(adata.obs["raw_clone_id"].notna())

result = tf.run(adata, donor_key="donor", sample_key="sample")
```

---

## 3. Calling clones separately (when you want to inspect clone calls first)

```python
contigs = tf.read_contigs("filtered_contig_annotations.csv")
# Attach donor onto contigs so clones stay strictly inside each donor
contigs["donor"] = contigs["cell_id"].map(adata.obs["donor"])

clone_series = tf.tl.define_clones_dandelion(
    contigs,
    donor_key="donor",
    use_light_chain=True,   # paired heavy+light (BCR) or beta+alpha (TCR)
    identity=0.85,          # default 0.85 for BCR; automatically 1.0 for TCR
)
adata.obs["clone_id"] = clone_series.reindex(adata.obs_names)
```

---

## 4. Common barcode / column pitfalls (and 1-line fixes)

| Symptom | Cause | Fix |
|---|---|---|
| `0 cells matched` or very few clones | Barcode prefix/suffix mismatch between `adata.obs_names` and contig `cell_id` | Inspect `adata.obs_names[:3]` vs `contigs["cell_id"].head(3)` and add the matching prefix/suffix to `contigs["cell_id"]` after `tf.read_contigs()`. |
| Warning: `Only 0 immunoglobulin/TCR genes were recognised` | `adata.var_names` are Ensembl IDs (or IG/TR genes were already removed) | Set `adata.var_names` to gene symbols if using Ensembl IDs; ignore safely if you already stripped IG/TR genes beforehand. |
| `adata.X` looks log-normalized | Counts were normalized before saving | Pass `counts_layer="counts"` (pointing to raw UMI counts) or supply your precomputed receptor-masked `basis="X_pca"`. |
| Two donors share the same clone ID | Clone caller numbered clones `1, 2, 3...` independently per donor | Always pass `donor_key="donor"` or prefix `obs["clone_id"]` with `donor + "|"`. |
