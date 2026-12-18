# Citing Threadfin

If you use **Threadfin** in your research, please cite the Threadfin software release (also available in [`CITATION.cff`](../CITATION.cff)):

> Zhu, C., Yang, Y., Chen, Z. & Tuong, Z. K. *Threadfin infers relationships between immune clones from paired single-cell RNA and receptor sequencing* (v4.7.0). Zenodo https://doi.org/10.5281/zenodo.23824521 (2026).

### Ready-to-paste Methods paragraph

Every `ThreadfinResult` object generates an exact, reproducible Methods paragraph with your settings, clone counts, and installed package versions:

```python
print(result.methods())
```

### Upstream tools to cite when used

Please also cite the core libraries and methods Threadfin builds on whenever you use them in your workflow:

- **Dandelion** (paired BCR/TCR clone calling): Suo, C. et al. *Nat. Biotechnol.* **42**, 40–51 (2024).
- **Scanpy** (single-cell preprocessing & `AnnData`): Wolf, F. A., Angerer, P. & Theis, F. J. *Genome Biol.* **19**, 15 (2018).
- **UMAP** (2-D clone map): McInnes, L., Healy, J., Saul, N. & Großberger, L. *J. Open Source Softw.* **3**, 861 (2018).
- **Leiden clustering** (clonal programmes): Traag, V. A., Waltman, L. & van Eck, N. J. *Sci. Rep.* **9**, 5233 (2019).
- **Harmony** (when `batch_key` is set): Korsunsky, I. et al. *Nat. Methods* **16**, 1289–1296 (2019).
- **Random Fourier features**: Rahimi, A. & Recht, B. *Adv. Neural Inf. Process. Syst.* **20**, 1177–1184 (2007).
- **Scirpy** (when loading `scirpy` TCR objects): Sturm, G. et al. *Bioinformatics* **36**, 4817–4818 (2020).
- **spaclone** (when pairing with spatial V(D)J preprocessing): https://github.com/Reynold4k/spaclone (Zenodo DOI `10.5281/zenodo.23826886`).
