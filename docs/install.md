# Installation

Threadfin runs on standard CPUs on **Linux, macOS, and Windows** with **Python 3.10–3.14**. No GPU and no R installation are required.

## 1. Recommended install (PyPI)

```bash
# Core package (simulated data, pre-called clone_id, T cells/barcodes, all statistical tests)
pip install threadfin

# + Dandelion 0.5.x for calling paired heavy+light (BCR) or beta+alpha (TCR) clones from raw contigs
pip install "threadfin[dandelion]"
```

If you also load `scirpy` `MuData` (`.h5mu`) files or want 2-D/3-D **FeatureMAP-GVA** branching layouts:

```bash
pip install "threadfin[dandelion,data,featuremap]"
```

## 2. Conda / Bioconda

```bash
conda create -n threadfin python=3.11 -y
conda activate threadfin
conda install -c conda-forge -c bioconda threadfin

# Optional: add Dandelion inside the same environment
pip install "threadfin[dandelion]"
```

For the exact environment used in [Tutorial 05 (GEO to results)](tutorials/05_end_to_end_tutorial.ipynb):

```bash
curl -LO https://raw.githubusercontent.com/Reynold4k/Threadfin/main/docs/tutorials/environment.yml
conda env create -f environment.yml
conda activate threadfin
```

For bit-for-bit manuscript package versions, install [`docs/tutorials/requirements-lock.txt`](tutorials/requirements-lock.txt).

## 3. Install from GitHub (latest development code)

```bash
pip install "git+https://github.com/Reynold4k/Threadfin.git"
```

## 4. R users (`Seurat` / `SingleCellExperiment`)

Use the companion R package [`Reynold4k/threadfinR`](https://github.com/Reynold4k/threadfinR):

```r
install.packages("remotes")
remotes::install_github("Reynold4k/threadfinR")
threadfin::install_threadfin()   # creates a self-contained "r-threadfin" Python environment
```

Restart R, then run `library(threadfin)`.

## 5. Quick verify (5 seconds)

```python
import threadfin as tf
print("Threadfin version:", tf.__version__)
adata = tf.sim.simulate_repertoire(n_clones=150, random_state=0)
res = tf.run(adata, donor_key="donor", sample_key="context", basis="X_pca", n_perm=50, n_boot=10, verbose=False)
print("Clonal ICC:", round(res.coherence["icc"], 3), "| Clones profiled:", len(res.clones))
```

## 6. Version compatibility notes

- **Reproducible clone IDs (`PYTHONHASHSEED=0`)**: Since v4.6.0, Threadfin automatically invokes Dandelion under hash seed `0` in every session—you do not need to set any environment variable manually.
- **`sc-dandelion` version pin**: `threadfin[dandelion]` pins `sc-dandelion>=0.5.7,<1` because Dandelion 1.0 changes clone-calling defaults.
- **Python 3.10–3.11 vs 3.12+ (`pynndescent`)**: `pyproject.toml` handles the `scanpy`/`pynndescent` pairing automatically (`pynndescent<0.7` on Python <3.12). Full cross-OS test results live in [Compatibility](COMPATIBILITY.md).
