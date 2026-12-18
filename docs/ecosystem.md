# Ecosystem integrations

Threadfin is modular and operates directly on standard `AnnData` objects, making it easy to combine with your favourite single-cell, repertoire, phylogenetic, spatial, and R tools.

---

## 1. Scanpy & scvi-tools (custom expression embeddings)

By default, `tf.run()` builds a receptor-masked 30-PC embedding (`X_threadfin`). If you already trained a batch-corrected embedding such as `X_scvi` or `X_pca_harmony`, pass it directly via `basis=`:

```python
import threadfin as tf

# Before training scVI / Harmony, mask all IG and TCR genes!
ig_tr = tf.pp.ig_gene_mask(adata.var_names, constant=True, tr_genes=True)
adata_for_scvi = adata[:, ~ig_tr].copy()
# ... train scVI -> store in adata.obsm["X_scvi"] ...

result = tf.run(
    adata,
    bcr="filtered_contig_annotations.csv",
    donor_key="donor",
    sample_key="sample",
    basis="X_scvi",
)
```

---

## 2. Dandelion & Immcantation (`Change-O` / `Dowser`)

- **Dandelion**: Threadfin's default clone caller (`tf.tl.define_clones_dandelion`) wraps `sc-dandelion 0.5.7` deterministically under `PYTHONHASHSEED=0`. You can also pass pre-computed Dandelion clone IDs via `adata.obs["clone_id"]`.
- **Immcantation / Change-O / Dowser**: Load Change-O AIRR `.tsv` tables directly via `bcr="changeo_db-pass.tsv"` (or use its `clone_id` column directly). If you reconstructed B-cell mutation trees with `Dowser` / `IgPhyML`, convert pairwise tree distances into a `LineageForest` (`tf.tl.lineage_forest`) and test whether close relatives inside a clone share transcriptional state (`tf.tl.lineage_heritability` — see [Tutorial 06](tutorials/06_time_tissue_and_evolution.md)).

---

## 3. Scirpy (T cells & `MuData`)

Pass a `scirpy` `MuData` (`.h5mu`) or `AnnData` straight to `bcr=`:

```python
import mudata as md
import threadfin as tf

mdata = md.read_h5mu("cd8_tcells.h5mu")
result = tf.run(mdata["gex"], bcr=mdata, donor_key="donor", sample_key="donor", strata_key="library")
```

Or use `scirpy`'s existing `clone_id` column (`adata.obs["clone_id"] = adata.obs["donor"].astype(str) + "|" + adata.obs["clone_id"].astype(str)`) and omit `bcr=`. See [Tutorial 07](tutorials/07_tcells_barcodes_and_spatial.md).

---

## 4. Seurat & SingleCellExperiment (`threadfinR`)

R users do not need to write Python scripts. Install [`Reynold4k/threadfinR`](https://github.com/Reynold4k/threadfinR) to run the exact same Threadfin engine directly on `Seurat`, `SingleCellExperiment`, or `.h5ad` objects:

```r
library(threadfin)

res <- run_threadfin(
  seurat_obj,
  bcr = read.csv("filtered_contig_annotations.csv"),
  donor_key = "donor",
  sample_key = "sample",
  test = c("isotype", "antigen_binding")
)
# Attach clone programmes straight back onto Seurat for DimPlot()
seurat_obj$clone_programme <- res$cells$clone_programme[match(colnames(seurat_obj), res$cells$cell)]
```

---

## 5. Spatial V(D)J (`spaclone`)

Multi-cell spatial capture arrays (such as 55-µm `Visium`) mix B cells with stromal and T-cell bystanders and can suffer from PCR barcode swapping. Combine **`spaclone`** and **`Threadfin`** cleanly in two steps:

1. **Clean & verify spatial receptors with [`spaclone`](https://github.com/Reynold4k/spaclone)** (`pp.preprocess_long_read` / `pp.preprocess_short_read`, `spaclone.run` location-trust check).
2. **Transfer a frozen scBCR Threadfin model (`tf.pp.FrozenExpressionModel`)** trained on B-cell-intrinsic non-IG genes onto the spatial spots—or run `spaclone.ext.threadfin` (`pip install "spaclone[threadfin]"`). Full walkthrough in [Tutorial 07](tutorials/07_tcells_barcodes_and_spatial.md).
