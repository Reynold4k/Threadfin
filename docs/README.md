# Threadfin documentation

Everything you need to understand, run, troubleshoot, and extend **Threadfin (`v1.0.0`)**, written in plain English for complete beginners and experienced computational immunologists alike.

## Start here

| Page | Best for |
|---|---|
| [Background & why Threadfin exists](background.md) | Complete beginners who want plain-English analogies before touching any code |
| [Installation](install.md) | Installing `threadfin`, `threadfin[dandelion]`, `threadfin[featuremap]`, Bioconda, or `threadfinR` |
| [Reading your data](reading_data.md) | Preparing 10x Cell Ranger, AIRR `.tsv`, Dandelion, Scirpy, barcodes, or spatial V(D)J inputs |
| [Tutorials 01–09](tutorials/index.md) | Step-by-step hands-on guides from a 1-minute offline run to real GEO, T cells, **Spatial V(D)J (Tutorial 08)**, and **Interpretability & Trajectories (Tutorial 09)** |
| [FAQ & troubleshooting](faq.md) | Fast answers to common errors, warnings, and parameter questions |

## Reference & advanced guides

| Page | Content |
|---|---|
| [Core API cheat sheet](api_core.md) | One-page summary of the functions you actually use day to day (`tf.run`, `tf.sp`, `tf.tl`, `tf.pl`) |
| [Full API reference](API.md) | Every public function, class, and argument auto-generated from docstrings |
| [Benchmarks & validation](benchmarks.md) | 20-real-dataset benchmark (Threadfin v1.0.0 vs Clonotrace, clone2vec, Benisse, CoNGA, scirpy), scaling, interpretability, and spatial validation |
| [Ecosystem integrations](ecosystem.md) | Pairing Threadfin with Scanpy, Dandelion, Scirpy, scVI, Immcantation/Dowser, Seurat (`threadfinR`), and `spaclone` |
| [Methods & equations](METHODS.md) | Full mathematical derivations behind every statistical step |
| [State densities](STATE_DENSITY.md) | Reference-atlas `StateDensityModel` for comparing clone compositions across cohorts |
| [Compatibility matrix](COMPATIBILITY.md) | Tested versions across Python 3.10–3.14, Dandelion, Scanpy, pynndescent, and OSes |
| [Citing Threadfin](citing.md) | How to cite Threadfin and the upstream tools it builds on |
| [Reclustering (v3 legacy)](RECLUSTERING.md) | Older v3 clonotype reclustering API kept for backward compatibility |
| [Releasing](RELEASING.md) | Maintainer checklist for PyPI and GitHub releases |
| [Manuscript & analyses](../manuscript/README.md) | Manuscript status, datasets, case studies, and reproduction scripts |
