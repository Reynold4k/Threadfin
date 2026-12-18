"""Clone manifold trajectories: FeatureMAP-GEX / FeatureMAP-GVA (2D & 3D), geodesic pseudotime, and branch dynamics.

Pairs Threadfin's receptor-blind clone profiles with:

* :func:`embed_featuremap` — native density-preserving (``mode="gex"``) and
  tangent-space variation (``mode="gva"``, 2-D or 3-D) FeatureMAP embeddings
  (Yang et al., *Nat. Comput. Sci.* 2026) applied directly to unscaled Threadfin
  clone profiles to resolve branching clonal fates without projection overlap;
* :func:`clone_pseudotime` — shortest-path Dijkstra geodesic pseudotime along
  the symmetric k-nearest-neighbour clone manifold graph;
* :func:`branch_dynamics` — binned mean +/- 95% bootstrap confidence intervals
  and raw / donor-demeaned Spearman tests of held-out biological readouts
  (class switching, SHM, spatial distance, antigen binding) along clonal paths.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.sparse.csgraph import connected_components, dijkstra
from sklearn.neighbors import NearestNeighbors

from ._utils import get_uns, h5ad_safe, log, require_positive_int
from .profiles import get_profiles

__all__ = [
    "embed_featuremap",
    "clone_pseudotime",
    "branch_dynamics",
]


def _import_featuremap():
    try:
        import featuremap
        return featuremap
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "FeatureMAP clone embeddings require the optional `featuremap` package "
            "(Yang et al., Nat. Comput. Sci. 2026; install with `pip install featuremap`)."
        ) from exc


def embed_featuremap(
    adata,
    *,
    mode: str = "gva",
    n_components: int = 2,
    n_neighbors: int = 35,
    min_dist: float = 0.3,
    threshold: float = 0.90,
    key_prefix: str | None = None,
    random_state: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """Embed unscaled Threadfin clone profiles with FeatureMAP-GEX or FeatureMAP-GVA (2D or 3D).

    Parameters
    ----------
    adata
        AnnData with computed :func:`threadfin.tl.clone_profiles`.
    mode
        ``"gva"`` (tangent-space variation embedding, ``output_variation=True``,
        ideal for multi-branch clonal trajectories such as PB vs GC or multi-arm
        human memory/plasmablast trifurcations) or ``"gex"`` (density-preserving
        expression embedding, ``output_variation=False``, recommended for compact
        single-axis spatial tissues).
    n_components
        ``2`` (standard 2-D layout) or ``3`` (native 3-D layout eliminating 2-D
        branch crossing).
    n_neighbors, min_dist, threshold
        FeatureMAP graph and tangent-SVD parameters.
    key_prefix
        Prefix for stored columns in ``clone_table`` (defaults to
        ``"featuremap_gva"`` or ``"featuremap_gex"``, with ``"_3d"`` appended
        when ``n_components == 3``).

    Returns
    -------
    DataFrame of clone coordinates indexed by clone ID (also added to
    ``adata.uns['threadfin']['profiles']['clone_table']``).
    """
    if mode not in ("gva", "gex"):
        raise ValueError("mode must be 'gva' or 'gex'.")
    if n_components not in (2, 3):
        raise ValueError("n_components must be 2 or 3.")
    prof = get_profiles(adata)
    feats = prof["features"]
    table = prof["clone_table"]
    X = feats.to_numpy(dtype=np.float64)
    k = int(min(n_neighbors, max(5, X.shape[0] - 2)))

    fm = _import_featuremap()
    FMClass = getattr(fm, "FeatureMAP", None)
    if FMClass is None:
        from featuremap.featuremap_ import FeatureMAP as FMClass  # type: ignore

    kw = dict(
        n_components=int(n_components),
        n_neighbors=k,
        min_dist=float(min_dist),
        output_variation=(mode == "gva"),
        random_state=int(random_state),
        verbose=False,
    )
    if mode == "gva":
        kw["threshold"] = float(threshold)

    emb = np.asarray(FMClass(**kw).fit_transform(X), dtype=np.float64)

    # Single-component connectivity check
    nn_k = min(15, X.shape[0] - 1)
    G = NearestNeighbors(n_neighbors=nn_k + 1).fit(emb).kneighbors_graph(emb, mode="connectivity")
    G = G.maximum(G.T)
    _, comp_labels = connected_components(G, directed=False)
    coherence = float(np.bincount(comp_labels).max() / len(emb))

    if key_prefix is None:
        key_prefix = f"featuremap_{mode}" + ("_3d" if n_components == 3 else "")
    axes = ("x", "y", "z")[:n_components]
    cols = [f"{key_prefix}_{ax}" for ax in axes]
    df = pd.DataFrame(emb, index=feats.index, columns=cols)
    for col in cols:
        table[col] = df[col].values
    # Mirror to standard x/y when 2D and no UMAP exists yet
    if n_components == 2 and "x" not in table.columns:
        table["x"] = emb[:, 0]
        table["y"] = emb[:, 1]
    get_uns(adata).setdefault("featuremap", {})[key_prefix] = h5ad_safe({
        "mode": mode,
        "n_components": int(n_components),
        "n_neighbors": int(k),
        "min_dist": float(min_dist),
        "threshold": float(threshold) if mode == "gva" else None,
        "coherence": coherence,
    })
    log(
        f"FeatureMAP-{mode.upper()} ({n_components}D, k={k}): {len(emb):,} clones, "
        f"single-component coherence = {coherence:.3f}.",
        verbose,
    )
    return df


def clone_pseudotime(
    adata,
    root_mask,
    *,
    basis: str = "umap",
    k: int = 15,
    key_added: str = "geodesic_pseudotime",
    verbose: bool = True,
) -> pd.Series:
    """Compute normalized shortest-path Dijkstra geodesic pseudotime along a clone manifold.

    Parameters
    ----------
    adata
        AnnData with computed :func:`threadfin.tl.clone_profiles`.
    root_mask
        Boolean array/Series aligned to ``clone_table`` (or clone ID / list of
        root clone IDs) marking the starting biological compartment (e.g.
        unswitched naive or pure follicular clones). The medoid of the root
        clones serves as the Dijkstra origin.
    basis
        Coordinate space for the geodesic k-NN graph: ``"umap"`` (``x, y``),
        ``"profiles"`` (full 30-D clone profiles), or any FeatureMAP column
        prefix (e.g. ``"featuremap_gva"``, ``"featuremap_gva_3d"``, ``"featuremap_gex"``).
    k
        Number of nearest neighbours in the symmetric Euclidean graph.
    key_added
        Column added to ``clone_table`` (normalized to ``[0, 1]``).
    """
    require_positive_int(k, "k")
    prof = get_profiles(adata)
    table = prof["clone_table"]
    feats = prof["features"]

    if basis == "profiles":
        X = feats.to_numpy(dtype=np.float64)
    elif basis == "umap":
        if "x" not in table.columns or "y" not in table.columns:
            raise ValueError("Clone UMAP coordinates ('x', 'y') not found; run tl.embed_clones() first.")
        X = table[["x", "y"]].to_numpy(dtype=np.float64)
    else:
        cols = [f"{basis}_{ax}" for ax in ("x", "y", "z") if f"{basis}_{ax}" in table.columns]
        if len(cols) < 2:
            raise KeyError(f"Basis '{basis}' coordinates not found in clone_table.")
        X = table[cols].to_numpy(dtype=np.float64)

    # Resolve root_mask (boolean array/Series or clone ID(s))
    if isinstance(root_mask, str):
        mask = table.index.astype(str).to_numpy() == root_mask
    elif isinstance(root_mask, pd.Series) and root_mask.dtype == bool:
        mask = root_mask.reindex(table.index).fillna(False).to_numpy(dtype=bool)
    else:
        arr = np.asarray(root_mask)
        if arr.dtype == bool and arr.shape[0] == len(table):
            mask = arr
        else:
            root_set = set(str(x) for x in arr)
            mask = table.index.astype(str).isin(root_set)

    r_idx = np.flatnonzero(mask)
    if r_idx.size == 0:
        raise ValueError("root_mask selected zero clones.")

    n = X.shape[0]
    kk = min(k + 1, n)
    dist, idx = NearestNeighbors(n_neighbors=kk).fit(X).kneighbors(X)
    rows = np.repeat(np.arange(n), kk - 1)
    cols = idx[:, 1:].ravel()
    vals = dist[:, 1:].ravel()
    G = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    G = G.maximum(G.T)

    cent = np.median(X[r_idx], axis=0)
    root_node = int(r_idx[np.argmin(np.linalg.norm(X[r_idx] - cent, axis=1))])
    d = dijkstra(G, directed=False, indices=root_node)

    # Connect any isolated component smoothly via shortest Euclidean bridge
    inf_m = ~np.isfinite(d)
    if inf_m.any() and (~inf_m).any():
        fin = np.flatnonzero(~inf_m)
        for i in np.flatnonzero(inf_m):
            dists_to_fin = np.linalg.norm(X[fin] - X[i], axis=1)
            j = fin[int(np.argmin(dists_to_fin))]
            d[i] = d[j] + float(dists_to_fin.min())

    d_max = float(np.nanmax(d))
    if d_max > 0:
        d = d / d_max

    ser = pd.Series(d, index=table.index, name=key_added)
    table[key_added] = ser.values
    log(
        f"clone geodesic pseudotime ('{basis}', k={k}): root='{table.index[root_node]}' "
        f"(from {r_idx.size} root clones) -> clone_table['{key_added}'].",
        verbose,
    )
    return ser


def branch_dynamics(
    adata,
    pseudotime_key: str,
    targets: Sequence[str] | str,
    *,
    branch_key: str | None = None,
    donor_key: str | None = "donor",
    n_bins: int = 8,
    n_boot: int = 500,
    random_state: int = 0,
) -> dict:
    """Summarize biological trends (binned mean +/- 95% CI & Spearman tests) along clone pseudotime.

    Returns a dictionary with ``"curves"`` (binned DataFrame per branch and
    target) and ``"stats"`` (raw and donor-demeaned Spearman ``rho`` and
    two-sided ``p_value`` per branch and target).
    """
    prof = get_profiles(adata)
    table = prof["clone_table"]
    if pseudotime_key not in table.columns:
        raise KeyError(f"'{pseudotime_key}' not in clone_table; run tl.clone_pseudotime() first.")
    target_list = [targets] if isinstance(targets, str) else list(targets)
    for t in target_list:
        if t not in table.columns:
            raise KeyError(f"Target '{t}' not found in clone_table.")

    branches = (
        [(str(b), table[branch_key].astype(str) == str(b)) for b in pd.unique(table[branch_key].dropna())]
        if branch_key is not None and branch_key in table.columns
        else [("all", pd.Series(True, index=table.index))]
    )
    rng = np.random.default_rng(random_state)
    curve_rows, stat_rows = [], []

    for bname, bmask in branches:
        sub = table[bmask].copy()
        pt = pd.to_numeric(sub[pseudotime_key], errors="coerce").to_numpy(dtype=float)
        ok_pt = np.isfinite(pt)
        if ok_pt.sum() < max(n_bins + 2, 10):
            continue
        sub = sub.iloc[np.flatnonzero(ok_pt)]
        pt = pt[ok_pt]
        edges = np.quantile(pt, np.linspace(0.0, 1.0, n_bins + 1))
        edges[0] -= 1e-9
        edges[-1] += 1e-9

        donors = sub[donor_key].astype(str).to_numpy() if donor_key and donor_key in sub.columns else None

        for t in target_list:
            y = pd.to_numeric(sub[t], errors="coerce").to_numpy(dtype=float)
            ok = np.isfinite(y)
            if ok.sum() < 10:
                continue
            r_raw, p_raw = stats.spearmanr(pt[ok], y[ok])
            r_dm, p_dm = np.nan, np.nan
            if donors is not None and len(np.unique(donors[ok])) >= 2:
                pt_dm, y_dm = pt[ok].copy(), y[ok].copy()
                d_ok = donors[ok]
                for dval in np.unique(d_ok):
                    dm = d_ok == dval
                    if dm.sum() > 1:
                        pt_dm[dm] -= pt_dm[dm].mean()
                        y_dm[dm] -= y_dm[dm].mean()
                r_dm, p_dm = stats.spearmanr(pt_dm, y_dm)
            stat_rows.append({
                "branch": bname, "target": t, "n_clones": int(ok.sum()),
                "rho": float(r_raw), "p_value": float(p_raw),
                "rho_donor_demeaned": float(r_dm) if np.isfinite(r_dm) else np.nan,
                "p_donor_demeaned": float(p_dm) if np.isfinite(p_dm) else np.nan,
            })

            for bi in range(n_bins):
                bm = (pt >= edges[bi]) & (pt < edges[bi + 1]) & ok
                vals = y[bm]
                if vals.size == 0:
                    continue
                if vals.size >= 2 and n_boot > 0:
                    idx_b = rng.integers(0, vals.size, size=(n_boot, vals.size))
                    means = vals[idx_b].mean(axis=1)
                    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
                else:
                    lo, hi = float(vals.mean()), float(vals.mean())
                curve_rows.append({
                    "branch": bname, "target": t, "bin": bi, "n": int(vals.size),
                    "pt_mid": float(np.median(pt[bm])),
                    "mean": float(vals.mean()), "ci_low": lo, "ci_high": hi,
                })

    return {"curves": pd.DataFrame(curve_rows), "stats": pd.DataFrame(stat_rows)}
