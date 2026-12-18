# Tutorial 03: Understanding, tuning, and trusting the clone map

A 2-D clone map puts **every clone (≥ 2 cells)** on a single scatter plot so you can see how clones relate across the whole repertoire. This short tutorial explains how Threadfin builds the map, why automatic tuning matters, how to score any map, and how to avoid over-interpreting 2-D UMAP coordinates.

---

## 1. Why default UMAP settings often shatter clone maps

Standard UMAP defaults (`n_neighbors=15, min_dist=0.1`) were built for tens of thousands of cells in discrete clusters. When you run those exact defaults on 500–2,000 immune clones that vary continuously, UMAP often rips one continuous population apart into **artificial floating islands**.

Since v4.3.0, `tf.run()` and `tf.tl.embed_clones()` automatically search a ladder of `(n_neighbors, min_dist)` settings (`map_n_neighbors="auto", map_min_dist="auto"`) and pick the most faithful layout that keeps connected populations together in one coherent piece.

---

## 2. Inspect automatic map tuning on a continuous bifurcation

```python
import threadfin as tf

# Simulate a continuous bifurcating landscape
adata = tf.sim.simulate_repertoire(scenario="bifurcation", n_clones=800, random_state=0)

result = tf.run(
    adata,
    donor_key="donor",
    sample_key="context",
    basis="X_pca",
    state_key="true_state",
    random_state=0,
)

# Inspect the winning UMAP parameters and quality metrics
map_params = adata.uns["threadfin"]["profiles"]["map_params"]
print(map_params)
```

Look at `map_params["quality"]`:
- **`coherence`**: fraction of clones sitting in the main connected component (near `1.0` means no torn-off fake islands; see `coherence_target`).
- **`local_fidelity`**: how faithfully 2-D neighbourhoods match true 30-D profile-space neighbourhoods.
- **`global_fidelity`**: correlation between 2-D map distances and true 30-D distances between clone profiles.
- **`score`**: combined quality score used by the automatic layout search.

---

## 3. Score or compare custom layouts with `tl.embed_clones` & `tl.map_quality`

You can test hand-picked UMAP settings and score them side by side against the automatic choice:

```python
features = adata.uns["threadfin"]["profiles"]["features"].to_numpy()

# Automatic layout (already computed by tf.run)
xy_auto = result.clones[["x", "y"]].to_numpy()
q_auto = tf.tl.map_quality(features, xy_auto)

# Compare with a tighter hand-set layout (use adata.copy() so we keep the auto layout on adata!)
adata_hand = adata.copy()
xy_hand = tf.tl.embed_clones(adata_hand, n_neighbors=15, min_dist=0.1, random_state=0)
q_hand = tf.tl.map_quality(features, xy_hand[["x", "y"]].to_numpy())

print("Auto layout quality:", {k: round(v, 3) for k, v in q_auto.items() if isinstance(v, float)})
print("Hand layout quality:", {k: round(v, 3) for k, v in q_hand.items() if isinstance(v, float)})
```

> **Reassuring fact:** Changing `n_neighbors` or `min_dist` on `tl.embed_clones()` changes **only** the 2-D display coordinates `(x, y)`. It **never** changes clonal coherence, clonal programmes, programme stability, or `profile_association` P values—all statistical tests live strictly in 30-D profile space!

---

## 4. Colour the clone map by any biological variable

```python
# Colour by clone programme, clone size, or any continuous/categorical clone-level column
tf.pl.clone_map(adata, color="clone_programme")
tf.pl.clone_map(adata, color="n_cells")

# Add your own clone-level annotation (e.g. fraction of switched cells, mean SHM)
# and plot it directly on the clone map
clones_df = adata.uns["threadfin"]["profiles"]["clone_table"]
clones_df["is_large"] = (clones_df["n_cells"] >= 10).astype(str)
tf.pl.clone_map(adata, color="is_large")
```

<p align="center">
  <img src="../_static/tutorial_clone_map.png" width="720" alt="Example clone map coloured by clone properties">
</p>

---

## 5. What a clone map DOES and DOES NOT show (trust checklist)

| What a clone map **DOES** show | What a clone map **DOES NOT** prove |
|---|---|
| Which clones share similar mixtures of transcriptional states | That two nearby clones share a common ancestor (clones are distinct V(D)J lineages) |
| Clones that bridge two cell-level clusters (e.g. GC + ASC clones sitting between pure GC and pure ASC clones) | Direction of differentiation or pseudotime from a single snapshot |
| Continuous gradients across the repertoire when coloured by held-out isotype, SHM, or division | Discrete cell types (always judge cluster discreteness by `result.programmes["stability"]`, not visual gaps!) |

For quantitative gradient tests without using 2-D UMAP coordinates at all, extract **profile PC1** (`adata.uns["threadfin"]["profiles"]["features"]`) or run `tf.tl.landscape_genes(adata)`—shown next in **[Tutorial 04: Step by Step](04_step_by_step.md)**.
