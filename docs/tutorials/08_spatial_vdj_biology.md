# Tutorial 08: Spatial V(D)J biology (from tissue spots to clonal microanatomy)

> **Who is this tutorial for?** Anyone who has a **spatial transcriptomics + BCR/TCR sequencing** dataset (such as **10x Visium + PacBio/long-read V(D)J**, **Slide-seq / AIR-SPACE 10 µm**, or **SIRUP**) and wants to map immune clones directly inside intact tissue—**even if you have never analysed spatial data before**.

---

## 1. Plain-English intuition: why spatial V(D)J needs two extra safeguards

Imagine looking at a slice of a human tonsil or mouse lymph node under a microscope. You have two types of measurements at each $(x, y)$ location ("spot" or "bead"):

1. **Gene expression** (which RNA transcripts were captured at that location), and
2. **Immune receptor sequences** (which B-cell or T-cell clone IDs were captured at that location).

That sounds just like single-cell RNA + V(D)J—so why can't you just plug raw spatial spots into standard single-cell PCA? Two simple biological reasons:

| Spatial trap | Everyday analogy | How `threadfin.sp` solves it automatically |
|---|---|---|
| **1. Bystander mixing (the "fruit smoothie" problem)** | A 55-µm Visium spot captures 5–15 cells together—often 2 B cells mixed with 10 stromal, epithelial, or T cells. Raw PCA mostly measures *"how much stroma vs epithelium is in this spot"* rather than B-cell clone state! | **`tf.sp.prepare_spatial_embedding()`** strips all immunoglobulin/TCR genes **and** renormalizes each spot strictly within a curated **B-cell-intrinsic (or T-cell-intrinsic) non-receptor gene panel**, filtering out bystander dilution cleanly. |
| **2. Multiple clones inside one spot** | One tissue spot can contain fragments of 2 or 3 different clones. | **`tf.sp.assign_dominant_clones()`** assigns the dominant clone (highest UMI/read count) per spot while recording each spot's clonal purity (`threadfin_spot_dominance`) and total clone count (`threadfin_spot_n_clones`). |
| **3. Circular "spatial" correlations** | Two clones that happen to overlap on the *same* Visium spot share the exact same spot RNA—so naive spatial correlation cheats! | **`tf.sp.spatial_colocalization()`** enforces a **strict zero-shared-spot rule**: each clone is compared *only* against its $k$ physically nearest distinct clones that share **zero spots or beads**, tested against within-section permutations! |

> **Golden rule of Threadfin Spatial:** Physical $(x, y)$ coordinates **NEVER** enter `clone_profiles()`. Threadfin builds clone profiles from gene expression alone (with zero receptor genes and zero spatial coordinates), and then asks whether those purely transcriptional clone profiles independently reconstruct real H&E tissue microanatomy!

---

## 2. One-call spatial analysis (`tf.sp.run_spatial`)

Let's run the entire spatial V(D)J pipeline in a single call. First, here is a tiny self-contained example you can run offline right now on any laptop (takes ~3 seconds):

```python
import anndata as ad
import numpy as np
import pandas as pd
import threadfin as tf

# ------------------------------------------------------------------
# Create a small toy 2-section spatial tissue (Follicle vs Extrafollicular)
# ------------------------------------------------------------------
rng = np.random.default_rng(0)
genes = [f"BGENE_{i}" for i in range(18)] + ["IGHG1", "IGHM", "STROMA_1", "STROMA_2"]
counts, meta = [], []

for sec in ("section_1", "section_2"):
    for cid in range(40):
        # 16 Follicle clones (left), 16 Extrafollicular clones (right), 8 Bridging clones (both!)
        kind = "Follicle" if cid < 16 else ("Extrafollicular" if cid < 32 else "Bridging")
        cx = rng.uniform(-100, -20) if kind == "Follicle" else rng.uniform(20, 100)
        cy = rng.uniform(-80, 80)
        for j in range(4):
            zone = ("Extrafollicular" if j >= 2 else "Follicle") if kind == "Bridging" else kind
            sx = (rng.uniform(25, 95) if zone == "Extrafollicular" else rng.uniform(-95, -25)) if kind == "Bridging" else cx + rng.normal(0, 8)
            sy = cy + rng.normal(0, 8)
            lam = np.full(len(genes), 1.5)
            lam[:9] = 14.0 if zone == "Follicle" else 1.5        # GC / follicle B genes
            lam[9:18] = 1.5 if zone == "Follicle" else 14.0      # extrafollicular / PC B genes
            lam[18:20] = 20.0                                    # IG genes (auto-masked!)
            lam[20:22] = rng.uniform(5.0, 40.0, 2)               # random stromal bystander noise!
            counts.append(rng.poisson(lam).astype(np.float32))
            meta.append({
                "clone_id": f"clone_{cid}",
                "section": sec,
                "x_um": float(sx),
                "y_um": float(sy),
                "he_zone": zone,
            })

adata = ad.AnnData(
    X=np.vstack(counts),
    obs=pd.DataFrame(meta, index=[f"spot_{i}" for i in range(len(meta))]),
    var=pd.DataFrame(index=genes),
)

# ------------------------------------------------------------------
# Run the complete spatial V(D)J workflow in one line!
# ------------------------------------------------------------------
b_panel = [f"BGENE_{i}" for i in range(18)]   # your lineage-intrinsic non-IG panel

sp_res = tf.sp.run_spatial(
    adata,
    clone_key="clone_id",
    section_key="section",
    coord_keys=("x_um", "y_um"),
    gene_panel=b_panel,
    min_panel_umi=5.0,
    compartment_key="he_zone",
    representation="hybrid",        # v1.0.0 default: exact mean + multi-scale ORF
    n_perm_coherence=200,
    n_perm_spatial=500,
    random_state=0,
)

print("1. Spatial Clonal Coherence (ICC):", round(sp_res["coherence"]["icc"], 3),
      "P =", sp_res["coherence"]["p_value"])
print("2. Zero-Shared-Spot Spatial Co-localization rho:", round(sp_res["colocalization"]["rho"], 3),
      "P =", sp_res["colocalization"]["p_value"])
print("3. 3-D Serial-Section Persistence rho:", round(sp_res["cross_section"]["spearman_rho"], 3),
      "P =", f"{sp_res['cross_section']['p_value']:.2e}")
print("4. Multi-compartment Bridging Clones detected:", int(sp_res["bridges"]["is_bridging"].sum()))
```

### How to read every single number above

| Output | Plain-English meaning | What a real positive spatial signal looks like |
|---|---|---|
| `sp_res["coherence"]` | **Spatial V(D)J library QC**: Are two spots carrying the same clone more transcriptionally alike than random spots in the same section? | `icc > null_mean` with `p_value < 0.05`. If a library suffered severe PCR barcode swapping, excess ICC collapses to `~0.00` (`P > 0.30`). |
| `sp_res["colocalization"]` | **Zero-shared-spot physical test**: Do transcriptionally similar clones physically sit near each other in tissue without sharing any capture spots? | Positive `rho` (`+0.25` to `+0.60` on real tonsil, LN, and thymus tissues) with permutation `p_value < 0.01`. |
| `sp_res["cross_section"]` | **3-D serial-section persistence**: If we fit Threadfin *completely independently* on serial section 1 and serial section 2, do clones shared across slices land at the same transcriptional state? | Strong positive `spearman_rho` (e.g. `ρ = +0.57` across human tonsil serial sections 12 & 13). |
| `sp_res["bridges"]` | **Multi-compartment bridging clones**: Clones physically spanning ≥ 2 anatomical niches (e.g. Follicle + Extrafollicular, or GC + Plasma-Cell zone). | High `state_spread` and intermediate/transitional profile positions compared to pure single-zone clones. |

---

## 3. Running spatial V(D)J step by step on your own Visium / Slide-seq / SIRUP data

When working with your own real spatial dataset, calling each step individually gives you full inspection at every checkpoint:

### Step 1: Assign dominant clones from a spot-by-clone V(D)J table (optional)
If your receptor sequencing (e.g. PacBio spatial V(D)J, Slide-TCR/BCR-seq, or `spaclone`) gives a long-format table with multiple clones per spot (`spot_id`, `clone_id`, `umi_count`):

```python
import pandas as pd
import threadfin as tf

receptor_df = pd.read_csv("spatial_vdj_spot_clones.tsv", sep="\t")
dom = tf.sp.assign_dominant_clones(
    adata,
    receptor_df,
    spot_key="spot_id",
    clone_key="clone_id",
    count_key="umi_count",
    min_purity=0.5,          # optional: require dominant clone >= 50% of spot V(D)J UMIs
    out_clone_key="clone_id",
)
print(dom.head())
```

### Step 2: Build a receptor-blind, bystander-cleaned spatial embedding
Pass your curated B-cell-intrinsic (or T-cell-intrinsic) gene panel from an external single-cell atlas (or omit `gene_panel=None` for single-cell-resolution platforms like ~10 µm Slide-seq / Visium HD where spots are nearly single cells):

```python
tf.sp.prepare_spatial_embedding(
    adata,
    gene_panel=b_intrinsic_genes,  # any IG/TCR genes in this list are auto-stripped!
    min_panel_umi=5.0,             # drop spots with < 5 lineage-intrinsic panel UMIs
    n_comps=30,
    key_added="X_threadfin",
    random_state=0,
)
```

> **Wait — what if I pass `section_key` as `donor_key`?**
> **Never pass `section_key` as `donor_key` when clones physically span serial sections!** A single biological clone can extend vertically through two adjacent 10-µm sections of the same tissue block. Keep `donor_key=None` (or set `donor_key` to the biological *patient/mouse*) and pass `strata_key="section"` to `clonal_coherence()` and `section_key="section"` to `spatial_colocalization()`.

### Step 3: Profile clones, test coherence, and run spatial tests

```python
# Hybrid v1.0.0 profiles (exact shrunk mean + multi-scale ORF, unsmoothed by default)
clones = tf.tl.clone_profiles(
    adata,
    clone_key="clone_id",
    basis="X_threadfin",
    context_key=None,         # keep section-to-section biology intact
    donor_key=None,           # allow clones to span serial sections
    representation="hybrid",
    min_cells=2,
    n_jobs=8,
)

# Section-stratified coherence QC
coh = tf.tl.clonal_coherence(adata, strata_key="section", n_perm=500, n_jobs=8)

# Zero-shared-spot physical spatial co-localization
coloc = tf.sp.spatial_colocalization(
    adata,
    coord_keys=("x_um", "y_um"),   # or obsm_spatial_key="spatial" for standard Visium!
    section_key="section",
    k=10,
    n_perm=1000,
)

# 3-D serial-section independent fit check
pers = tf.sp.cross_section_persistence(adata, section_key="section", basis="X_threadfin")

# Detect multi-compartment bridging clones (using H&E pathology zones)
bridges = tf.sp.spatial_bridges(adata, compartment_key="he_zone")
```

### Step 4: Plot your clones back onto the physical tissue!

```python
# Colour spots in physical tissue by each clone's receptor-blind Threadfin PC1 axis
tf.pl.spatial_clones(adata, section_key="section", section="section_1", save="tissue_pc1.png")

# Highlight the top 5 multi-compartment bridging clones directly in tissue coordinates
tf.pl.spatial_bridges(adata, bridges, section_key="section", section="section_1", top_n=5, save="tissue_bridges.png")
```

---

## 4. What Threadfin discovered on 3 real Spatial V(D)J platforms (Manuscript Figure 6)

Across three completely independent published spatial V(D)J technologies (human tonsil Visium + PacBio, mouse draining lymph node 10-µm AIR-SPACE, and human myasthenia gravis thymus SIRUP):

- **Reconstructs H&E microanatomy blind to coordinates & IG genes**: Threadfin profile PC1 cleanly separates follicular/GC clones from extrafollicular/plasma-cell clones (human tonsil `ρ = 0.72`, `P = 4.9 × 10⁻⁸²`; mouse 10-µm LN `ρ = 0.44`, `P = 1.6 × 10⁻²¹`; human MG thymus ectopic GCs `ρ = 0.56`, `P = 3.5 × 10⁻³⁰`).
- **Passes strict zero-shared-spot physical co-localization on all 3 platforms**: `ρ = +0.28` to `+0.55` (`P < 0.001` on all three tissues).
- **Captures 3-D persistence across serial tissue slices**: Independent fits on human tonsil sections 12 and 13 correlate at `ρ = +0.57` (`P = 2.6 × 10⁻⁸`, 82 shared clones).
- **Resolves real anatomical bridging clones**: Clones physically spanning follicular and extrafollicular niches sit cleanly between pure follicular and pure extrafollicular clones, with elevated within-clone `state_spread`.

---

## 5. Common beginner mistakes in Spatial V(D)J (and quick fixes)

| Mistake | Why it hurts | Quick 1-line fix |
|---|---|---|
| Using `adata.obsm["X_pca"]` built on whole-tissue Visium genes | Stromal and epithelial genes drown out B/T-cell clone states | Run `tf.sp.prepare_spatial_embedding(adata, gene_panel=b_intrinsic_genes)` |
| Forgetting to drop low-B-cell spots | Empty stromal spots have noisy ratios after renormalization | Keep `min_panel_umi=5.0` (default) |
| Passing `donor_key="section"` across serial slices | Threadfin raises an error when a 3-D clone appears in 2 sections | Pass `donor_key="patient"` (or `None`) and `section_key="section"` |
| Testing spatial correlation across clones that share spots | Shared spots copy identical expression, inflating correlation | Always use `tf.sp.spatial_colocalization()` (enforces zero shared spots) |
| Keeping `representation="kernel"` with heavy `smooth=15` on 10-µm beads | Over-smoothing blurs fine sub-follicular micro-niches | Use Threadfin v1.0.0 default `representation="hybrid"` (`smooth=0`) |

**Next:** Learn how to explain *which genes* drive every clone axis and trace branching differentiation paths in **[Tutorial 09: Feature Interpretability & Clone Trajectories](09_interpretability_and_trajectories.md)**.
