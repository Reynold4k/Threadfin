# Tutorial 02: Analysing your own scRNA + BCR/TCR data

This tutorial walks through running **Threadfin** on a real dataset—from checking your inputs and choosing the right grouping keys to validating clone profiles against orthogonal biology.

Need exact syntax for loading 10x, AIRR `.tsv`, multi-sample prefixes, `Dandelion`, or `Scirpy`? Keep **[Reading Your Data](../reading_data.md)** open alongside this page.

---

## Step 1: Prepare your `AnnData` (4 quick checks)

Before running Threadfin, make sure your `AnnData`:
1. **Contains one immune lineage** (for example, all B cells including naive, GC, memory, plasmablasts, and plasma cells—**do not drop plasma cells** if you want to see GC-to-ASC clonal links!).
2. **Has raw UMI counts** in `adata.X` (or in `adata.layers["counts"]`, passed via `counts_layer="counts"`).
3. **Uses gene symbols** in `adata.var_names` (`IGHG1`, `TRBC2`, not `ENSG00000...`) so Threadfin recognizes and masks all IG/TCR genes.
4. **Has clean donor and library columns** in `adata.obs` with no `NaN` values.

```python
import anndata as ad
import threadfin as tf

adata = ad.read_h5ad("b_cells.h5ad")

# Quick 3-line sanity check
print("Cells x genes:", adata.shape)
print("Recognised IG+TR genes:", int(tf.pp.ig_gene_mask(adata.var_names, constant=True, tr_genes=True).sum()))
print("Donors:", adata.obs["donor"].nunique(), "| Libraries:", adata.obs["sample"].nunique())
```

---

## Step 2: Choose `donor_key`, `sample_key`, `strata_key`, and `batch_key`

Getting these four arguments right is the **single most important step** in Threadfin. Follow this table:

| Your experimental design | What to pass to `tf.run(...)` | Why |
|---|---|---|
| **One library per donor** (e.g. 8 human PBMC donors) | `donor_key="donor", sample_key="donor"` | Centres out donor batch shifts and shuffles clones inside each donor. |
| **Multiple tissues or time points per donor**, sequenced in separate libraries (e.g. Peyer's patch + lamina propria, or d0 + d7) | `donor_key="donor", sample_key="donor", strata_key="library"` | Keeps tissue / time-point biology intact (not centred away!) while coherence still permutes clone labels inside each library. |
| **FACS-sorted gates sequenced in separate libraries** (e.g. GC vs nonGC, Dark Zone vs Light Zone) | `donor_key="donor", sample_key="donor", strata_key="library"` | Same reason: centring on `library` would erase the gate difference you want to study. |
| **Strong nonlinear batch effect between donors/batches** | Add `batch_key="batch"` (or `"donor"`) | Runs Harmony inside `pp.prepare_embedding` after stripping IG/TR genes. |

> **Golden rule:** Never put a biological variable you want to compare (tissue, time point, disease group, FACS gate) into `sample_key`! `sample_key` subtracts the mean of each group before profiling clones.

---

## Step 3: Run `tf.run()` with held-out biological labels

Never use RNA-derived cell-type clusters alone to "validate" clone profiles—they came from the same expression matrix. Instead, pass **orthogonal measurements** (excluded from expression space) into `test=[...]`:
- **BCR sequence**: heavy-chain `isotype` / subclass (`IGHD/M`, `IGHG1`, `IGHA1`...), V-region `mutation_frequency` (SHM)
- **Experimental measurements**: antigen-bait binding, recombinant ELISA, division reporters (`H2B-mCherry`), CITE-seq surface proteins, lineage-fate sorting labels, or follow-up time points

```python
# Example: reading contig-level BCR/TCR chains (10x .csv or AIRR .tsv)
# Note: sequence_alignment / germline_alignment come from AIRR .tsv (e.g. airr_rearrangement.tsv), not 10x .csv.
contigs = tf.read_contigs("airr_rearrangement.tsv")
heavy = contigs[contigs["locus"] == "IGH"].drop_duplicates("cell_id").set_index("cell_id")
adata.obs["isotype"] = heavy["c_call"].reindex(adata.obs_names)
if "sequence_alignment" in heavy.columns and "germline_alignment" in heavy.columns:
    adata.obs["shm"] = tf.tl.mutation_frequency(heavy).reindex(adata.obs_names)

result = tf.run(
    adata,
    bcr=contigs,                        # or omit if adata.obs["clone_id"] is already set
    donor_key="donor",
    sample_key="donor",                 # nuisance context
    strata_key="library",               # finest library/tube unit for coherence permutations
    state_key="cell_type",              # RNA cell-type label: DESCRIBES programmes only!
    composition_weight="clones",        # give every clone equal weight in composition barplot
    test=["isotype", "shm"],            # orthogonal BCR labels tested via donor x size null
    n_jobs=8,                           # parallelize map search & bootstrap (exact same numbers)
    random_state=0,
)

print(result.summary())
result.plot("my_dataset_overview.png")
```

---

## Step 4: Audit your result with the 4-point safety check

Before putting any figure into a paper, run these four checks:

### Check 1: Is clonal coherence real above sample composition?
```python
print(result.coherence)
```
Compare `icc` against `null_mean`. If `null_mean` is large (say `0.25`), that shows how strongly library composition would have confounded a naive test—and `excess = icc - null_mean` with `p_value < 0.01` confirms genuine clonal structure on top of it.

### Check 2: Did one skewed donor create a donor-specific branch?
Donor centring shifts every clone of a donor relative to that donor's overall cell-type mix. If Mouse 3 had 60% plasma cells while Mice 1–2 had 15%, Mouse 3's plasma-cell clones can sit on their own branch! Always check donor composition by programme:

```python
import pandas as pd
print(pd.crosstab(result.clones["donor"], result.clones["clone_programme"], normalize="columns").round(2))
```

If one programme comes almost entirely from one donor, rerun without centring (`sample_key=None`, keeping `strata_key="library"`) to verify whether that branch merges while your biological finding stays intact (see Supplementary Fig. 5 of the Threadfin paper).

### Check 3: Watch for `sample_level=True` flags in `result.profile_tests`
```python
profile_tests_df = pd.DataFrame([
    {"label": k, **{m: v.get(m) for m in ("r2", "null_mean", "excess_r2", "p_value", "sample_level")}}
    for k, v in result.profile_tests.items()
])
print(profile_tests_df)
```
If `sample_level=True`, every cell inside a sequencing library shares the same label value (for example, FACS gates sorted into separate tubes). Report that caveat openly—library batch effects cannot be separated unless libraries were crossed across gates or replicated!

### Check 4: Programme stability vs continuous gradients
```python
print(result.programmes)
```
- Programmes with **`stability >= 0.75`** are reproducible groups.
- Programmes with **`stability < 0.60`** (or if Threadfin returned only 1 programme) indicate a **smooth continuum**, not discrete clusters! Do not force discrete cluster comparisons—instead inspect continuous axes (`adata.uns["threadfin"]["profiles"]["features"]`) and run `tf.tl.landscape_genes(adata)` ([Tutorial 04](04_step_by_step.md)).

---

## Step 5: Map clone programmes back onto single cells (and inspect marker genes)

`tf.run()` writes `adata.obs["clone_programme"]` automatically for every cell belonging to a profiled clone:

```python
import scanpy as sc

# Compare cell-level state vs clone programme on your cell UMAP
sc.pl.umap(adata, color=["cell_type", "clone_programme"])

# Which genes distinguish programmes (even inside ONE cell type, e.g. plasmablasts only!)?
markers = tf.tl.programme_markers(adata, state_key="cell_type", state="Plasmablast")
print(markers.head(15))
```

Passing `state_key="cell_type", state="Plasmablast"` asks a sharp biological question: *among plasmablasts that look alike on the cell UMAP, which genes differ depending on which clone programme they belong to?*

---

## Step 6: Save everything cleanly

```python
result.clones.to_csv("clones.csv")
profile_tests_df.to_csv("profile_tests.csv", index=False)
adata.write_h5ad("analyzed_threadfin.h5ad")
print(result.methods())
```

## What next?

- Want to inspect or customize the 2-D clone map? Go to **[Tutorial 03: The Clone Map](03_clone_map.md)**.
- Want to compare `representation="kernel"` vs `"mean"` or run individual steps? Go to **[Tutorial 04: Step by Step](04_step_by_step.md)**.
- Want a real published dataset walkthrough from GEO download to biology? Open **[Tutorial 05: GEO to Results](05_end_to_end_tutorial.ipynb)**.
