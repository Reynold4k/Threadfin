# Background and why Threadfin exists (a plain-English guide for complete beginners)

> **New to single-cell immune repertoires or spatial V(D)J?** You are in the exact right place. This 5-minute guide uses **everyday analogies and zero heavy math** to explain what a clone is, what goes wrong in standard pipelines, and how **Threadfin (`v1.0.0`)** fixes every single one of those traps.

---

## 1. The simplest biological picture: cells vs. clones

Imagine a classroom full of students. Each student is an individual **cell**, and each student's mood/activity right now is their **gene expression state** (measured by **scRNA-seq** or **spatial transcriptomics**).

Now imagine you also know each student's **family surname**—their **immune receptor sequence (BCR or TCR)** or **lineage barcode**. Every cell descended from the same activated ancestor B cell or T cell shares the same surname and forms one **clone**:

- **Clone A** in a lymph node might have 8 cells proliferating in the germinal centre (GC) and 2 cells exporting out as antibody-secreting plasma cells.
- **Clone B** right next to it might have 10 cells that are *all* pure GC B cells.
- **Clone C** in a human tonsil tissue slice might physically bridge the follicle germinal centre and the surrounding extrafollicular zone.

Paired single-cell (or spatial) RNA + V(D)J sequencing gives you **both** pieces of information at once: every cell's **state** and its **clone family**.

---

## 2. Five traps that break standard cell-level pipelines

Almost every routine `Scanpy` or `Seurat` workflow treats **one cell = one independent data point**. That is great for discovering cell types, but it breaks in five concrete ways when you study clones:

### Trap 1: Giant clones drown out small clones ("pseudoreplication")
Suppose Donor 1 has **one giant 300-cell clone** and **150 small 2-cell clones**. If you test whether IgG⁺ cells differ from IgM⁺ cells at the *cell level*, that single giant clone gets **300 votes** while each small clone gets 2. Standard cell-level tests pretend sister cells are statistically independent—producing fake `P = 10⁻⁵⁰` results even on random noise!

### Trap 2: Plain clone averages erase mixed ("bridging") clones
If you fix Trap 1 by taking the simple average expression of every clone, a new trap appears:
- **Clone A** has 50% germinal-centre cells (score `−4`) and 50% plasma cells (score `+4`) → average = **`0`**.
- **Clone B** has 100% of its cells sitting quietly in one middle transitional state (score `0`) → average = **`0`**.

Both clones get the **exact same average**, even though Clone A is actively bifurcating across two compartments while Clone B is stuck in one state!

### Trap 3: Most *in vivo* clones have only 2 to 5 cells
In real human and mouse tissues, **60%–93% of expanded clones are captured as just 2–5 cells**.
- Tools that discard clones smaller than 10 cells (such as `Clonotrace`'s default) throw away **70%–98%** of your real biological repertoire!
- Conversely, raw averages of 2-cell clones are noisy and blur genuine biological gradients.

### Trap 4: Receptor genes and sample batch effects fake clonal similarity
1. **Receptor genes in PCA**: Sister cells transcribe the exact same rearranged `IGHV` / `TRBV` and constant-region genes. Leave those genes in PCA and sister cells cluster together purely because they share a receptor sequence—not because they share a cell state!
2. **Sample confounding**: Sister cells usually come from the same donor, library, or tissue slice. Shuffling clone IDs across *all* cells mistakes batch effects for clonal biology.

### Trap 5: Spatial V(D)J spots are "fruit smoothies"
In spatial V(D)J (like 55-µm 10x Visium), each spot mixes 2–5 B cells together with 10 surrounding stromal, epithelial, or T cells. Naive PCA on raw Visium spots mostly measures *"how much stroma is in this spot"*—and naive spatial correlations cheat whenever two clones share the same spot.

---

## 3. How Threadfin v1.0.0 solves every trap (step by step)

![Threadfin v1.0.0 workflow](_static/threadfin_workflow.png)

1. **Hide all immune receptor genes (`tf.pp.prepare_embedding` / `tf.sp.prepare_spatial_embedding`)**
   Threadfin strips every immunoglobulin (`IGH/IGK/IGL`) and TCR (`TRA/TRB/TRG/TRD`) gene before PCA. For spatial spots, `tf.sp.prepare_spatial_embedding()` also renormalizes counts strictly inside a lineage-intrinsic non-receptor gene panel so bystander stromal cells vanish.

2. **Centre every cell against its own sample (`context_key`)**
   Threadfin subtracts the average state of each cell's nuisance sampling unit (e.g., library or donor). Every clone is described by **how its cells stand out from the other cells sampled right alongside it**.

3. **Build a Hybrid Empirical-Bayes Clone Profile (`tf.tl.clone_profiles`, default `representation="hybrid"`)**
   Instead of choosing between a plain mean (which misses bridging clones) and a noisy black-box kernel, Threadfin v1.0.0 combines **both** in one fast, variance-balanced vector:
   - **Exact shrunk cell-state mean** — keeps >92% direct linear interpretability back to non-IG genes and cell states (`tf.tl.explain_profiles`), AND
   - **Multi-scale Orthogonal Random Fourier Features (ORF)** at two bandwidths (`1.0×` and `0.5×` median distance) — captures the full cell-state distribution so bimodal bridging clones stay separated from intermediate clones!
   - **Empirical-Bayes shrinkage (BLUP)** — measures between-clone variance ($\tau^2$) versus within-clone noise ($\sigma^2$) and gently pulls tiny 2-cell clones toward the population average in proportion to their noise, while leaving large clones untouched. **Every clone with ≥ 2 cells is kept—never throw away small clones!**
   - Automatically records **`state_spread`** and **`bridging_score`** for every clone so multi-compartment bridging clones jump right out of the table.

4. **Test hypotheses strictly at the clone level with honest nulls**
   - **`tf.tl.clonal_coherence()`**: Measures clonal ICC ($\tau^2 / (\tau^2 + \sigma^2)$) and shuffles clone labels *strictly inside each sample or tissue section (`strata_key`)*.
   - **`tf.tl.embed_clones()`**: Auto-tunes a connected 2-D Clone UMAP (or 2-D/3-D **FeatureMAP-GVA**) so continuous biological trajectories never shatter into fake islands.
   - **`tf.tl.find_programmes()`**: Finds clonal programmes where every split passes a Gaussian split test and every group gets a within-clone bootstrap stability score.
   - **`tf.tl.profile_association()` & `tf.tl.association_test()`**: Tests held-out labels (antigen binding, isotype, SHM, sort gate, fate) by permuting clone labels *inside the same donor and clone-size bin*.
   - **`tf.sp.spatial_colocalization()` & `tf.sp.cross_section_persistence()`**: Tests physical spatial organization strictly across **zero-shared-spot** neighbours and across independent 3-D serial tissue sections—while physical coordinates stay 100% blind during profiling!

---

## 4. Which representation should a beginner use?

| Option | When to use it | Speed & behavior |
|---|---|---|
| **`representation="hybrid"`** *(default in v1.0.0)* | **Recommended for almost all datasets** (single-cell BCR/TCR/barcodes AND spatial V(D)J). | Best overall accuracy across 20 real datasets (101 biological targets), >92% linear gene explainability, preserves bimodal bridging clones, **~1 s median** (max ~8 s on 200k cells). |
| `representation="mean"` | Ultra-fast baseline (`< 0.9 s` even on 200k cells) or purely unimodal centroid modelling. | Linear shrunken centroid only (cannot distinguish bimodal vs intermediate clones with identical means). |
| `representation="kernel"` | Reproducing legacy v4.x single-scale smoothed RFF runs (`smooth=15`). | Backward-compatible single-scale Gaussian RFF kernel mean embedding. |

Not sure on your own dataset? Run **`tf.tl.compare_representations(adata, "your_target")`** and let Threadfin cross-validate all three in seconds!

---

## 5. Where do I go next? (Beginner roadmap)

- **Install in 30 seconds:** [Installation](install.md)
- **Run your first analysis in 1 minute (zero downloads):** [Tutorial 01: Getting Started](tutorials/01_getting_started.md)
- **Bring your own 10x / AIRR / Seurat files:** [Reading Your Data](reading_data.md) → [Tutorial 02: Your Own Data](tutorials/02_your_data.md)
- **Analysing Spatial V(D)J tissue slices?** Jump to [Tutorial 08: Spatial V(D)J Biology](tutorials/08_spatial_vdj_biology.md)
- **Want driving genes & branching trajectories?** Read [Tutorial 09: Interpretability & Trajectories](tutorials/09_interpretability_and_trajectories.md)
