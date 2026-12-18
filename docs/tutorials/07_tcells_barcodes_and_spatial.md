# Tutorial 07: CD8+ T cells, lineage barcodes, and spatial V(D)J

Threadfin needs only two things for every cell: **a receptor-blind expression embedding** and **a clone ID**. That means the exact same framework works directly outside B cells—on **T cells**, **synthetic lineage barcodes**, and **spatial V(D)J tissue sections**.

---

## 1. Human or mouse T cells (`10x TCR`, `AIRR`, `Scirpy`, CITE-seq, pMHC)

In our validation on **184,443 human CD8+ T cells** (10x 4-Donor 50-pMHC dCODE + CITE-seq + scTCR, with **0 TCR genes** in expression space), receptor-blind Threadfin clone profiles separated EBV vs Flu specificity at **LODO AUROC 0.98** and CMV vs Flu at **0.92**, and predicted held-out Half-B CITE-seq surface proteins (`CD45RA`, `CD45RO`, `HLA-DR`, `PD-1`) from Half-A RNA alone.

### Running Threadfin on scRNA + scTCR data
Pass your 10x TCR contigs, AIRR `.tsv`, or `scirpy` `MuData` directly as `bcr=`:

```python
import anndata as ad
import threadfin as tf

adata = ad.read_h5ad("cd8_tcells.h5ad")   # raw UMI counts

result = tf.run(
    adata,
    bcr="tcr_filtered_contig_annotations.csv",   # or a scirpy MuData / AnnData!
    donor_key="donor",
    sample_key="donor",                          # or "sample" if nuisance batch
    strata_key="sample",
    test=["pmhc_specificity", "adt_CD45RA"],     # orthogonal pMHC or CITE-seq protein labels!
    n_jobs=8,
    random_state=0,
)

print(result.summary())
result.plot("tcell_overview.png")
```

What happens automatically for T cells?
1. **`pp.prepare_embedding`** automatically strips **both** immunoglobulin (`IG*`) and T-cell receptor (`TRAV/J/C`, `TRBV/D/J/C`, `TRG*`, `TRD*`) genes—so T-cell clones never group together via shared `TRBV` transcripts.
2. **`tl.define_clones_dandelion`** automatically detects TCR chains and switches junction identity to **`1.0`** (identical paired beta+alpha CDR3, since T cells do not undergo somatic hypermutation).

> **Tip for supervised T-cell prediction:** On unimodal T-cell effector states (like EBV vs Flu or CMV vs Flu), try both `representation="kernel"` (default) and `representation="mean"` (`tf.tl.clone_profiles(..., representation="mean")`): lower-variance centroid means often edge out kernel profiles by `0.015–0.02` AUROC on unimodal effector comparisons, while `kernel` wins on heterogeneous mixtures like `CMV vs other` ([Benchmarks](../benchmarks.md)).

---

## 2. Non-VDJ lineage barcodes (LARRY, CRISPR, lentiviral tracing)

If your clones come from lentiviral barcodes (`LARRY`, `CellTag`, `WATERMELON`), CRISPR scarring, or mitochondrial mutations rather than V(D)J sequencing, you don't need `Dandelion` at all!

Just place your clone IDs in `adata.obs["clone_id"]` (with `NaN` for unbarcoded cells) and **omit `bcr=`**:

```python
import anndata as ad
import threadfin as tf

adata = ad.read_h5ad("larry_hematopoiesis.h5ad")

# Prefix barcode IDs with biological replicate/mouse so IDs never collide across replicates
adata.obs["clone_id"] = (
    adata.obs["replicate"].astype(str) + "|" + adata.obs["larry_barcode"].astype(str)
).where(adata.obs["larry_barcode"].notna())

result = tf.run(
    adata,
    donor_key="replicate",
    sample_key="replicate",
    strata_key="library",
    time_key="day",               # optional: test clonal memory across tracing days!
    state_key="cell_type",
    random_state=0,
)
print(result.summary())
```

---

## 3. Spatial V(D)J (Visium, Slide-seq / AIR-SPACE 10 µm, SIRUP)

**New in Threadfin `v1.0.0`:** Spatial V(D)J analysis is now a **first-class built-in module (`threadfin.sp`)**! See **[Tutorial 08: Spatial V(D)J Biology](08_spatial_vdj_biology.md)** for the full step-by-step beginner guide.

Here is the 5-line quickstart using native `tf.sp.run_spatial()`:

```python
import threadfin as tf

sp_res = tf.sp.run_spatial(
    adata_spatial,
    clone_key="clone_id",
    section_key="section",
    coord_keys=("x_um", "y_um"),      # or obsm_spatial_key="spatial" for standard Visium
    gene_panel=b_intrinsic_genes,     # optional non-IG panel to remove stromal bystander mixing
    compartment_key="he_zone",        # optional H&E pathology label for bridging-clone analysis
    representation="hybrid",          # v1.0.0 default (unsmoothed exact mean + multi-scale ORF)
)

print(sp_res["coherence"])            # section-stratified spatial library QC
print(sp_res["colocalization"])       # zero-shared-spot physical spatial co-localization test
print(sp_res["cross_section"])        # 3-D serial-section independent persistence
tf.pl.spatial_clones(adata_spatial, section_key="section", save="spatial_pc1.png")
```

For raw long-read PacBio receptor denoising and PCR-chimera QC before Threadfin, you can also pair `tf.sp` with [`spaclone`](https://github.com/Reynold4k/spaclone), or project a frozen single-cell atlas model (`tf.pp.FrozenExpressionModel`) onto spatial spots. Read **[Tutorial 08](08_spatial_vdj_biology.md)** for full details and troubleshooting.
