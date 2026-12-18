# FAQ and troubleshooting

Quick, direct answers to the most common questions when running **Threadfin (`v1.0.0`)**.

---

## 1. Choosing keys: `donor_key`, `sample_key`, `strata_key`, `batch_key`

**Q: What is the difference between these four arguments? This confuses everyone at first!**

Here is the plain-English cheat sheet:

| Argument | What it means | Rule of thumb |
|---|---|---|
| `donor_key` | The biological individual (mouse, patient) | Clones are never merged across donors, and `profile_association` / `association_test` permute clone labels **within each donor**. |
| `sample_key` | The nuisance context whose average expression gets subtracted before profiling clones | Put **nuisance** variables here (donor, batch, lane). **NEVER** put a tissue, time point, or FACS gate here if you want to compare clones across tissues/time points/gates! |
| `strata_key` | The finest sampling unit (sequencing library / tube) inside which `clonal_coherence` shuffles clone labels | Defaults to `sample_key`. When tissues, time points, or sort gates sit in separate libraries, set **`sample_key="donor", strata_key="sample"`** so biology is preserved while coherence still controls library composition. |
| `batch_key` | Optional Harmony batch integration key inside `pp.prepare_embedding` | Usually `None` (context centring already removes linear shifts). Set `batch_key="donor"` or `"batch"` only when strong non-linear batch effects separate donors on the cell UMAP. |

**Concrete examples:**
- **One library per donor (standard PBMC / lymph node):** `donor_key="donor", sample_key="donor"`
- **Multiple tissues or time points per donor (separate libraries, e.g. Peyer's patch + lamina propria, or d0 + d7):** `donor_key="donor", sample_key="donor", strata_key="library"`
- **Sorted FACS gates sequenced in separate libraries (e.g. GC vs non-GC, mCherry-low vs high):** `donor_key="donor", sample_key="donor", strata_key="library"`
- **One single mouse / donor with one library:** `donor_key="mouse", sample_key="mouse"` *(note: results are descriptive of that individual and do not establish replication across animals).*

---

## 2. Interpreting outputs and warnings

**Q: Most of my clones have reliability < 0.5. Should I filter them out?**
**No!** Never filter clones by reliability (`min_cells=2` is the default on purpose). In real *in vivo* datasets, 60%–93% of clones have only 2–5 cells (75%–93% with 2–4 cells in our mouse and human cohorts) and low raw reliability. Threadfin's empirical-Bayes BLUP shrinkage **already** pulls small clones toward the mean according to their size. Dropping low-reliability clones double-penalizes small clones and can empty your dataset.

**Q: Threadfin returned only 1 programme (or unstable programmes with Jaccard < 0.60). Did my analysis fail?**
**Not at all!** Many immune populations vary along a **smooth continuum** (for example, recent cell division in a germinal centre, or continuous class-switching and SHM progression) rather than breaking into discrete islands.
- A single programme simply means no clean split beat the Gaussian null—**not** that there is no clonal biology!
- Check `result.coherence` (is clonal ICC significant?), `result.profile_tests` (does an orthogonal label explain continuous profile variance `R²`?), and run `tf.tl.landscape_genes(adata)` or inspect profile PC1 (`adata.uns["threadfin"]["profiles"]["features"]`).
- Treat programme stability (`result.programmes["stability"]`) using Hennig's rule of thumb: **≥ 0.75** stable, **0.60–0.75** fuzzy/borderline, **< 0.60** do not interpret as a separate cluster.

**Q: What does `sample_level=True` in `result.profile_tests` / `result.summary()` mean?**
It means every cell inside a given sequencing library has the **same value** of the label you tested (for example, you FACS-sorted Dark Zone into Library A and Light Zone into Library B). In that design, biological differences and sequencing-library batch effects are completely confounded unless you have a crossed library design (like Fig. 4 of the Threadfin paper) or replicate libraries per condition. Threadfin flags this automatically so you never publish a library artifact by mistake.

**Q: Can I draw arrows or infer differentiation direction from the 2-D clone UMAP?**
**No.** Two clones sitting close on the clone map share a similar distribution of cell states—that does **not** prove shared ancestry or direction of differentiation. To support directionality, pair the clone map with irreversible molecular markers (e.g., 5'→3' heavy-chain class switching, V-region SHM, genetic lineage reporters, or longitudinal follow-up time points).

**Q: Should I use `representation="hybrid"` (default), `"kernel"`, or `"mean"`?**
- Start with **`representation="hybrid"`** (default in v1.0.0): it combines exact shrunk first-moment coordinates with multi-scale Orthogonal Random Fourier Features (unsmoothed by default), achieving the #1 overall accuracy across 20 real single-cell and spatial datasets, **> 92% direct linear gene explainability** (`tf.tl.explain_profiles()`), and strong bimodal/bridging clone separation (`state_spread` and `bridging_score`) in ~1 s median.
- Use **`representation="mean"`** if you only need an ultra-fast (`< 0.9 s` on 200k cells) purely linear centroid baseline.
- Use **`representation="kernel"`** only to reproduce legacy v4.x smoothed single-scale RFF runs (`smooth=15`).
- On any dataset with a numeric biological readout, run **`tf.tl.compare_representations(adata, "your_target")`** to compare all three directly in seconds ([Benchmarks](benchmarks.md)).

---

## 3. Data & technical troubleshooting

**Q: Why did I get a warning `Only 0 immunoglobulin/TCR genes were recognised`?**
Either (a) your `adata.var_names` are Ensembl IDs (`ENSG...`) instead of gene symbols (`IGHG1`, `TRBC2`), in which case set `adata.var_names` to gene symbols before calling `tf.run()`; or (b) you already stripped IG/TR genes earlier, in which case you can ignore the warning safely.

**Q: Can I pass a custom embedding like `X_scvi` or `X_pca_harmony`?**
Yes: pass `basis="X_scvi"` to `tf.run(...)`. Just make sure you excluded immunoglobulin and TCR genes **before** training scVI/Harmony (`tf.pp.ig_gene_mask(adata.var_names, constant=True, tr_genes=True)`).

**Q: Does Threadfin work on T cells, CRISPR/LARRY lineage barcodes, or spatial V(D)J?**
Yes!
- **T cells**: pass 10x TCR contigs, AIRR `.tsv`, or a `scirpy` `AnnData`/`MuData` as `bcr=`. TCR genes are masked automatically and clones use identical beta+alpha junctions (`identity=1.0`).
- **Lineage barcodes**: put barcode clone IDs in `adata.obs["clone_id"]` and omit `bcr=`.
- **Spatial V(D)J**: Threadfin `v1.0.0` includes native spatial V(D)J support in **`tf.sp`** (`tf.sp.run_spatial()`, `assign_dominant_clones()`, `prepare_spatial_embedding()`, `spatial_colocalization()`, `cross_section_persistence()`, `spatial_bridges()`), removing stromal bystander mixing via lineage-intrinsic panel renormalization and enforcing zero-shared-spot physical co-localization testing—see **[Tutorial 08: Spatial V(D)J Biology](tutorials/08_spatial_vdj_biology.md)**. Never pass `section_key` as `donor_key` when clones span 3-D serial tissue sections!

**Q: Why do Dandelion clone IDs match across sessions without setting `PYTHONHASHSEED=0`?**
Since `threadfin 4.6.0`, Threadfin automatically invokes Dandelion under hash seed `0` in a clean subprocess whenever your current session wasn't started with `PYTHONHASHSEED=0`.

**Q: How do I save a run and reload `ThreadfinResult` later?**
```python
adata.write_h5ad("threadfin_analyzed.h5ad")
# Later:
import anndata as ad, threadfin as tf
adata = ad.read_h5ad("threadfin_analyzed.h5ad")
result = tf.ThreadfinResult.from_adata(adata)
print(result.summary())
```
