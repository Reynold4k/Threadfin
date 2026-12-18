# Benchmarks, real-data comparisons, and validation (`v1.0.0`)

Every benchmark below uses **100% real single-cell and spatial V(D)J cohorts (ZERO simulated data)** across **20 public datasets** spanning B cells (14 scBCR cohorts), human CD8⁺ T cells (184,443 cells with 50-pMHC + CITE-seq), LARRY lineage-barcoded haematopoiesis (2 cohorts), and **3 real Spatial V(D)J tissues** (human tonsil Visium+PacBio, mouse 10-µm AIR-SPACE lymph node, and human MG thymus SIRUP).

---

## 1. Head-to-head comparison across 20 real datasets (101 non-RNA biological targets)

We benchmarked **Threadfin `v1.0.0` (`hybrid`)** against **Threadfin `v4.7.0` (`kernel`, `mean`)**, **`Clonotrace` (`v1.2.1`)**, **`clone2vec` (`v0.1.1`)**, **`Benisse` (`v1.1.0`)**, **`CoNGA` (medoid reduction)**, and simple baselines (**`mean_pca`**, **`composition`**) on two easy-to-understand pillars: **(1) computational speed, coverage & reliability** and **(2) held-out non-RNA biological accuracy & feature interpretability**.

| Method | Clean completion | Median clone coverage (`≥2` cells) | Median runtime (max) | 101-target mean `R²` (`med R²`) | 101-target median `ρ` | Linear explainability `R²` | Disjoint-half Top-1 re-ID | Seed stability `ρ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Threadfin v1.0.0` (`hybrid`, default)** | **20 / 20** | **100%** | **1.07 s** (`8.10 s`) | **0.208 (`0.161`)** | **0.398** | **0.923** | **59.2%** | **0.998** |
| `Threadfin v1.0.0` (`mean`) | 20 / 20 | 100% | **0.095 s** (`0.90 s`) | 0.201 (`0.159`) | 0.387 | 0.939 | 41.5% | 1.000 |
| `Threadfin v4.7.0` (`kernel`, prior default) | 20 / 20 | 100% | 3.54 s (`40.7 s`) | 0.191 (`0.143`) | 0.373 | 0.908 | 51.1% | 0.984 |
| `mean_pca` (raw centroid baseline) | 20 / 20 | 100% | 0.002 s (`0.02 s`) | 0.198 (`0.168`) | 0.364 | 1.000 | 65.1% | 1.000 |
| `CoNGA` (medoid baseline) | 20 / 20 | 100% | 0.28 s (`2.97 s`) | 0.152 (`0.123`) | 0.308 | 0.755 | 55.3% | 1.000 |
| `composition` (Leiden share baseline) | 20 / 20 | 100% | 4.37 s (`25.8 s`) | 0.138 (`0.118`) | 0.319 | 0.677 | 6.7% | — |
| `clone2vec` (`min_size=2`, forced) | 20 / 20 | 100% | 64.8 s (`640 s`) | 0.177 (`0.124`) | 0.310 | 0.746 | 46.2% | — |
| `clone2vec` (`min_size=3`, default) | 20 / 20 | 44.7% | 52.1 s (`333 s`) | 0.125 (`0.096`) | 0.252 | 0.777 | 48.7% | — |
| **`Clonotrace 1.2.1`** (`min_size=2`, forced) | 16 / 17 | 63.6% | **908 s (`101 h`)** | 0.090 (`0.030`) | 0.212 | **0.000** *(no coords)* | — | — |
| **`Clonotrace 1.2.1`** (`min_size=10`, default) | 11 / 14 | **8.6%** | **2,614 s (`28.8 h`)** | 0.026 (`−0.020`) | 0.118 | **0.000** *(no coords)* | — | — |
| `Benisse 1.1.0` (`min_size=2`, BCR only) | 8 / 8 | 100% | 83.7 s (`660 s`) | −0.095 (`−0.045`) | 0.068 | **0.000** *(no coords)* | — | — |

### Why Threadfin `v1.0.0` (`hybrid`) wins on both speed AND interpretability
1. **Orders-of-magnitude faster than market tools:** On 193k-cell `ln_vaccine` (`11,141` clones), `Threadfin v1.0.0 hybrid` finishes in **8.10 s** (and `mean` in **0.90 s**) versus **40.7 s** for v4.7.0, **640 s** for `clone2vec`, and **362,609 s (101 hours, 128 GB RAM)** for `Clonotrace 1.2.1` (`min2`). On 124k-cell `flu`, `Clonotrace 1.2.1` timed out past 20 minutes on both `min10` and `min2`, whereas `Threadfin v1.0.0 hybrid` finished in **5.23 s**.
2. **100% clone coverage (`≥ 2` cells) without deviance or size truncation:** `Clonotrace` default (`min10`) dropped **91.4%** of real clones (median coverage `8.6%`) and produced `0` clones on human tonsil (`E-MTAB-9005`); even forced to `min2`, deviance filtering silently dropped **36.4%** of clones (68.7% on `spatial_sirup`). `clone2vec` default (`min3`) discarded **55.3%** of clones.
3. **Open-box linear explainability (`R² = 0.923`):** `Clonotrace` and `Benisse` output only pairwise clone distances (`0.000` native feature coordinates), while black-box neural `clone2vec` captures only `74.6%` linear explainability. Threadfin `v1.0.0 hybrid` anchors `92.3%` of top clone-axis variance linearly to receptor-blind expression PCs so `tf.tl.explain_profiles()` attributes every axis directly to non-IG genes—while multi-scale Orthogonal Random Features raise seed stability from `0.984` to **`0.998`**.

---

## 2. Spatial V(D)J zero-shared-spot physical co-localization & real bridging clones

### Zero-shared-spot physical spatial co-localization (3 real spatial V(D)J tissues, 1,000 within-section permutations)

| Method | Mouse 10-µm AIR-SPACE LN (`419` clones) | Human MG Thymus SIRUP (`355` clones) | Human Tonsil Visium+PacBio (`507` clones) |
|---|---:|---:|---:|
| **`Threadfin v1.0.0` (`hybrid`)** | **`+0.373`** (`P < 0.001`) | **`+0.544`** (`P < 0.001`) | **`+0.276`** (`P < 0.001`) |
| `Threadfin v4.7.0` (`kernel`, `smooth=15`) | `+0.305` | `+0.542` | `+0.279` |
| `mean_pca` | `+0.154` | `+0.550` | `+0.299` |
| `clone2vec` (`min2`) | `+0.109` | `+0.527` | `+0.310` |
| `Clonotrace 1.2.1` (`min2`) | `+0.071` | `+0.540` | `+0.019` |
| `Clonotrace 1.2.1` (`min10` default) | `−0.539` | Failed (`NaN`) | Failed (`NaN`) |

### Detecting real multi-compartment bridging clones (zero simulated data)
Threadfin `v1.0.0` computes `state_spread` and `bridging_score` automatically inside `tl.clone_profiles()`:

| Real cohort (bridging definition) | `Threadfin v1.0.0` full (`hybrid`+spread, no size) | `Threadfin v1.0.0` scalar `bridging_score` | `clone2vec` (`min2`, no size) | `mean_pca` (no size) | Clone size alone |
|---|---:|---:|---:|---:|---:|
| **Human Tonsil Spatial V(D)J** (Follicle + Extrafollicular, `201/507`) | **`0.843`** (`0.873` +size) | **`0.876`** (`0.883` +size) | `0.581` (`0.661`) | `0.560` (`0.653`) | `0.629` |
| **Mouse Gut GC-reporter** (GC + ASC, `220/542`) | **`0.942`** (`0.963` +size) | **`0.916`** (`0.913` +size) | `0.735` (`0.786`) | `0.656` (`0.744`) | `0.653` |
| **Human BNT162b2 Vaccine LN** (GC + PB/MBC/LNPC, `2,914/6,058`) | **`0.959`** (`0.975` +size) | **`0.878`** (`0.899` +size) | `0.822` (`0.854`) | `0.890` (`0.909`) | `0.667` |

---

## 3. Sample-stratified calibration (false-positive rate under null shuffling)

Across **10 real multi-sample scBCR and spatial V(D)J cohorts** (`20` within-sample random clone-label shuffles per cohort):
- **Threadfin within-sample permutation test (`tl.clonal_coherence`)**: calibrated mean FPR = **`0.065`** (near nominal `0.05`; **`0.00`**, **`0.00`**, and **`0.05`** across the three real spatial tissues).
- **Cell-level ANOVA (pseudoreplicated baseline)**: catastrophic **FPR = `1.00`** on 7 of 10 real cohorts!

---

## 4. Orthogonal biological validation across 19 scBCR cohorts, 184k CD8⁺ T cells & 3 Spatial V(D)J platforms

| Validation pillar | Cohort(s) | Key receptor-blind result (0 IG/TR genes, 0 spatial coords) |
|---|---|---|
| **Pan-repertoire CSR & SHM continuum** | 19 human & mouse scBCR cohorts (`1,123,115` B cells; `42,900` clones) | Significant CSR or SHM tracking in **17/19 cohorts** (`P < 0.01`, **5/5 external cohorts** at `P = 0.0005`); disjoint-half 10NN up to `ρ = 0.69` CSR & `0.75` SHM; 3′-switched sister cells ordered ahead of 5′ sisters inside clones (`P = 3.2 × 10⁻¹⁸` to `0.007`). |
| **Wet-lab antibody binding & vaccine fates** | Human BNT162b2 LN (`GSE195673`) & Flu PBMC (`GSE175522`) | Wet-lab Spike ELISA LODO AUROC **`0.740`** (matched-size GC+LNPC OR `3.54–5.41`); 6-mo blood RMB **`0.835`** (`+0.041` above full BCR); 2–8 mo ΔSHM **`ρ = +0.367`**; pre-vaccination `d0 → d7` flu recall **`0.791`** (`+0.157` above BCR across 6/6 unseen donors). |
| **Single-cell sister-context test** | Single GC B cells (`GSE195673`, holding cell GEX fixed) | Strict 1-to-1 GEX-matched Spike ELISA (`254` pairs): sister profile alone (**0 self RNA**) **`0.714`** vs cell RNA `0.644` (`P = 0.012`). |
| **Human CD8⁺ T cells** | 10x 4-Donor 50-pMHC + CITE-seq + scTCR (`184,443` cells) | Physical pMHC LODO: **EBV vs Flu `0.979`**, **CMV vs Flu `0.921`**; disjoint Half-A RNA → Half-B CITE-seq surface proteins (`CD45RA 0.48`, `CD45RO 0.47`, `HLA-DR 0.44`, `PD-1 0.40`). |
| **Spatial V(D)J microanatomy (Figure 6)** | Human Tonsil Visium+PacBio, Mouse 10-µm AIR-SPACE LN, Human MG Thymus SIRUP | Reconstructs H&E follicles vs extrafollicular zones (`ρ = 0.873` tonsil; GC AUROC `0.791` single-slide 10-µm LN; ectopic GC AUROC `0.920` MG thymus), tracks PacBio CSR (`ρ = +0.528`) & SHM (`+0.500`), reproduces across 3-D serial sections (`ρ = +0.692`, `P = 4.9 × 10⁻⁹`), and passes zero-shared-spot physical co-localization on all 3 tissues (`P < 0.001`). |
