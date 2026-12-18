"""Feature interpretability & diagnostic tools for Threadfin clone profiles.

Unlike black-box neural clone embeddings (e.g. skip-gram or deep autoencoders)
or coordinate-less distance-matrix methods (e.g. label-spreading OT distances),
Threadfin represents every clone in a transparent, variance-decomposed feature
space anchored directly to receptor-blind gene expression. This module provides
direct, human-readable biological explanations of clone axes and clone diversity:

* :func:`explain_profiles` — maps each clone profile principal axis directly
  back to top positively and negatively associated non-receptor genes, cell-state
  composition correlations, variance share, clonal ICC, and 5-fold cross-validated
  linear explainability ``R²``.
* :func:`clone_diversity` — computes per-clone Shannon entropy across cell
  states, with optional fixed-size rarefaction controlling for clone size.
* :func:`compare_representations` — empirical side-by-side comparison of
  ``"hybrid"``, ``"kernel"``, and ``"mean"`` clone profiles on any held-out
  biological target.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

from ._utils import get_basis, get_uns, h5ad_safe, log, require_obs
from .pp import ig_gene_mask
from .profiles import clone_profiles, get_profiles

__all__ = [
    "explain_profiles",
    "clone_diversity",
    "compare_representations",
]


def _rank_corr_matrix(X_cl: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Fast vectorized Spearman correlation between every column of ``X_cl`` (C x G) and ``axes`` (C x A)."""
    # Rank-transform columns
    Xr = np.apply_along_axis(stats.rankdata, 0, X_cl)
    Ar = np.apply_along_axis(stats.rankdata, 0, axes)
    Xr -= Xr.mean(axis=0, keepdims=True)
    Ar -= Ar.mean(axis=0, keepdims=True)
    xn = np.linalg.norm(Xr, axis=0, keepdims=True)
    an = np.linalg.norm(Ar, axis=0, keepdims=True)
    xn = np.where(xn > 1e-12, xn, np.nan)
    an = np.where(an > 1e-12, an, np.nan)
    return (Xr / xn).T @ (Ar / an)


def explain_profiles(
    adata,
    *,
    n_axes: int = 3,
    state_key: str | None = None,
    layer: str | None = "log_norm",
    top_genes: int = 15,
    exclude_receptor_genes: bool = True,
    verbose: bool = True,
) -> dict:
    """Explain the biological meaning of Threadfin's top clone profile axes.

    Maps each principal axis of the clone profile matrix directly back to:
    1. **Variance share** explained across clones;
    2. **Linear explainability ``R²``** (5-fold cross-validated Ridge ``R²`` from
       receptor-blind cell-state embedding coordinates to clone axes, quantifying
       how transparently the clone space reflects expression coordinates);
    3. **Top positively & negatively driving non-receptor genes** (clone-level
       Spearman correlation with mean gene expression across each clone's cells);
    4. **Cell-state composition correlations** (when ``state_key`` is given).

    Returns
    -------
    dict with keys ``"axis_summary"``, ``"top_genes"``, ``"state_correlations"``,
    and ``"linear_explainability_r2"``.
    """
    prof = get_profiles(adata)
    table = prof["clone_table"]
    feats = prof["features"]
    clone_key = prof["params"]["clone_key"]
    basis = prof["params"]["basis"]

    F = feats.to_numpy(dtype=np.float64)
    Fc = F - F.mean(axis=0)
    u, s, _ = np.linalg.svd(Fc, full_matrices=False)
    total_var = float(np.sum(s ** 2))
    n_ax = int(min(n_axes, u.shape[1], int((s > 1e-12).sum())))
    axes = u[:, :n_ax] * s[:n_ax]
    var_share = (s[:n_ax] ** 2) / max(total_var, 1e-12)

    # Map cells to profiled clones
    c2i = {str(c): i for i, c in enumerate(table.index.astype(str))}
    raw_c = adata.obs[clone_key].astype(object).to_numpy()
    codes = np.array([c2i.get(str(v), -1) if pd.notna(v) else -1 for v in raw_c], dtype=np.int64)
    ok = codes >= 0
    n_cl = len(table)
    member = sp.csr_matrix((np.ones(ok.sum()), (codes[ok], np.flatnonzero(ok))), shape=(n_cl, adata.n_obs))
    n_c = np.maximum(np.asarray(member.sum(axis=1)).ravel(), 1.0)

    # 1. Quantitative 5-fold CV linear explainability R² from receptor-blind basis PCs -> clone axes
    X_emb = get_basis(adata, basis)
    X_cl_emb = np.asarray(member @ np.nan_to_num(X_emb, nan=0.0)) / n_c[:, None]
    X_cl_emb = X_cl_emb - X_cl_emb.mean(axis=0)
    folds = np.arange(n_cl) % 5
    preds = np.zeros_like(axes)
    if n_cl >= 15:
        for f in range(5):
            tr, te = folds != f, folds == f
            preds[te] = Ridge(alpha=1.0).fit(X_cl_emb[tr], axes[tr]).predict(X_cl_emb[te])
        ax_lin_r2 = [
            max(0.0, 1.0 - float(np.sum((axes[:, j] - preds[:, j]) ** 2)) / max(float(np.sum((axes[:, j] - axes[:, j].mean()) ** 2)), 1e-12))
            for j in range(n_ax)
        ]
    else:
        ax_lin_r2 = [np.nan] * n_ax
    w_var = var_share / max(float(np.sum(var_share)), 1e-12)
    overall_lin_r2 = float(np.nansum(w_var * np.asarray(ax_lin_r2)))

    # 2. Gene-level attribution (if expression matrix has genes)
    gene_rows = []
    if adata.n_vars > 0:
        expr = adata.layers[layer] if (layer is not None and layer in adata.layers) else adata.X
        if expr is not None:
            gnames = pd.Index(adata.var_names.astype(str))
            keep_g = ~ig_gene_mask(gnames, constant=True, tr_genes=True) if exclude_receptor_genes else np.ones(len(gnames), dtype=bool)
            # Restrict to HVGs if > 4000 genes for speed while keeping full interpretability
            if keep_g.sum() > 4000 and "highly_variable" in adata.var.columns:
                hvg_m = adata.var["highly_variable"].to_numpy(dtype=bool) & keep_g
                if hvg_m.sum() >= 50:
                    keep_g = hvg_m
            g_idx = np.flatnonzero(keep_g)
            if g_idx.size > 0:
                sub_expr = expr[:, g_idx]
                cl_gene = member @ sub_expr
                cl_gene = cl_gene.toarray() if sp.issparse(cl_gene) else np.asarray(cl_gene, dtype=np.float64)
                cl_gene = cl_gene / n_c[:, None]
                corrs = _rank_corr_matrix(cl_gene, axes)  # (n_genes, n_ax)
                sel_names = gnames[g_idx].to_numpy()
                for j in range(n_ax):
                    cj = corrs[:, j]
                    valid_g = np.isfinite(cj)
                    if not valid_g.any():
                        continue
                    v_idx = np.flatnonzero(valid_g)
                    ord_g = v_idx[np.argsort(cj[v_idx])]
                    neg_i = ord_g[:top_genes]
                    pos_i = ord_g[-top_genes:][::-1]
                    for rank_k, gi in enumerate(pos_i, 1):
                        gene_rows.append({"axis": f"PC{j + 1}", "direction": "positive", "rank": rank_k,
                                          "gene": str(sel_names[gi]), "spearman_rho": float(cj[gi])})
                    for rank_k, gi in enumerate(neg_i, 1):
                        gene_rows.append({"axis": f"PC{j + 1}", "direction": "negative", "rank": rank_k,
                                          "gene": str(sel_names[gi]), "spearman_rho": float(cj[gi])})

    # 3. Cell-state composition correlations
    state_rows = []
    if state_key is not None and state_key in adata.obs.columns:
        st_ser = adata.obs[state_key].astype(object)
        st_valid = ok & st_ser.notna().to_numpy()
        if st_valid.any():
            st_cats = pd.Categorical(st_ser.to_numpy()[st_valid].astype(str))
            sc_mat = sp.csr_matrix(
                (np.ones(st_valid.sum()), (codes[st_valid], st_cats.codes)),
                shape=(n_cl, len(st_cats.categories)),
            ).toarray()
            row_tot = np.maximum(sc_mat.sum(axis=1, keepdims=True), 1.0)
            st_frac = sc_mat / row_tot
            st_corrs = _rank_corr_matrix(st_frac, axes)
            for si, sname in enumerate(st_cats.categories):
                rec = {"state": str(sname), "mean_clone_fraction": float(st_frac[:, si].mean())}
                for j in range(n_ax):
                    rec[f"PC{j + 1}_rho"] = float(st_corrs[si, j])
                state_rows.append(rec)

    ax_summary = pd.DataFrame({
        "axis": [f"PC{j + 1}" for j in range(n_ax)],
        "variance_share": var_share,
        "linear_explainability_r2": ax_lin_r2,
    })
    res = {
        "axis_summary": ax_summary,
        "top_genes": pd.DataFrame(gene_rows),
        "state_correlations": pd.DataFrame(state_rows),
        "linear_explainability_r2": overall_lin_r2,
        "representation": prof["params"].get("representation", "unknown"),
    }
    get_uns(adata)["profile_explanation"] = h5ad_safe({
        "linear_explainability_r2": overall_lin_r2,
        "axis_summary": ax_summary,
    })
    log(
        f"profile explanation ({res['representation']}): top-{n_ax} linear explainability "
        f"R² = {overall_lin_r2:.3f}; {len(gene_rows)} gene loadings computed.",
        verbose,
    )
    return res


def clone_diversity(
    adata,
    state_key: str,
    *,
    clone_key: str | None = None,
    min_annotated_cells: int = 2,
    rarefy_n: int | None = None,
    n_resamples: int = 200,
    random_state: int = 0,
    key_added: str = "state_entropy",
    verbose: bool = True,
) -> pd.Series:
    """Compute clone-level transcriptional state diversity (Shannon entropy across cell states).

    Optionally computes size-controlled **rarefied Shannon entropy** (averaging
    across ``n_resamples`` random subsets of ``rarefy_n`` annotated cells per
    clone, as in Figure 3 and Supplementary Fig. 3) to separate genuine clonal
    multipotency from clone-size sampling effects.
    """
    prof = get_profiles(adata)
    table = prof["clone_table"]
    clone_key = clone_key or prof["params"]["clone_key"]
    require_obs(adata, clone_key, state_key, context="clone_diversity")

    obs = adata.obs[[clone_key, state_key]].dropna().copy()
    obs["_c"] = obs[clone_key].astype(str)
    obs["_s"] = obs[state_key].astype(str)
    obs = obs[obs["_c"].isin(set(table.index.astype(str)))]
    ct = pd.crosstab(obs["_c"], obs["_s"]).reindex(table.index, fill_value=0)
    counts = ct.to_numpy(dtype=np.int64)
    totals = counts.sum(axis=1)

    ent = np.full(len(table), np.nan, dtype=np.float64)
    ok = totals >= int(min_annotated_cells)
    if ok.any():
        p = counts[ok] / totals[ok, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ent[ok] = -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    ser = pd.Series(ent, index=table.index, name=key_added)
    table[key_added] = ser.values

    if rarefy_n is not None and rarefy_n >= 2:
        rng = np.random.default_rng(random_state)
        r_ent = np.full(len(table), np.nan, dtype=np.float64)
        for i in np.flatnonzero(totals >= int(rarefy_n)):
            # Expand state indices for clone i and draw n_resamples subsets without replacement
            row = counts[i]
            pool = np.repeat(np.arange(row.size), row)
            acc = 0.0
            for _ in range(n_resamples):
                sub = rng.choice(pool, size=int(rarefy_n), replace=False)
                bc = np.bincount(sub, minlength=row.size)
                pr = bc[bc > 0] / float(rarefy_n)
                acc += float(-np.sum(pr * np.log(pr)))
            r_ent[i] = acc / n_resamples
        table[f"{key_added}_rarefied_{rarefy_n}"] = r_ent

    log(
        f"clone state diversity ('{state_key}'): computed for {int(ok.sum()):,} clones "
        f"(median Shannon H = {float(np.nanmedian(ent)):.3f}).",
        verbose,
    )
    return ser


def compare_representations(
    adata,
    target_key: str,
    *,
    representations: Sequence[str] = ("hybrid", "kernel", "mean"),
    k: int = 15,
    random_state: int = 0,
    verbose: bool = True,
) -> pd.DataFrame:
    """Empirically compare ``hybrid``, ``kernel``, and ``mean`` profiles on a held-out biological target.

    Evaluates donor-demeaned leave-one-out k-NN ``R²`` and Spearman ``rho`` on
    identical profiled clones without overwriting the currently stored
    ``adata.uns['threadfin']['profiles']``.
    """
    from .stats import clone_labels

    prof = get_profiles(adata)
    p = dict(prof["params"])
    saved = {k_: v_ for k_, v_ in prof.items()}
    clone_key = p["clone_key"]
    y_ser = clone_labels(adata, target_key, clone_key=clone_key, how="auto")
    if not pd.api.types.is_numeric_dtype(y_ser):
        raise ValueError(f"compare_representations requires a numeric (or fraction) target, got '{target_key}'.")

    rows = []
    try:
        for rep in representations:
            tab = clone_profiles(
                adata, clone_key=clone_key, basis=p["basis"], context_key=p.get("context_key"),
                donor_key=p.get("donor_key"), representation=rep, min_cells=p.get("min_cells", 2),
                n_components=p.get("n_components", 30), random_state=random_state, verbose=False,
            )
            F = adata.uns["threadfin"]["profiles"]["features"].loc[tab.index].to_numpy(dtype=np.float64)
            yv = y_ser.reindex(tab.index).to_numpy(dtype=float)
            ok = np.isfinite(yv)
            if ok.sum() < k + 5:
                continue
            Fm, ym = F[ok], yv[ok].copy()
            if "donor" in tab.columns:
                dv = tab["donor"].to_numpy()[ok]
                for d in pd.unique(dv):
                    dm = dv == d
                    if dm.sum() > 1:
                        ym[dm] -= ym[dm].mean()
            nn = NearestNeighbors(n_neighbors=min(k + 1, len(Fm))).fit(Fm)
            dists, idx = nn.kneighbors(Fm)
            nb_d, nb_i = dists[:, 1:], idx[:, 1:]
            sig = np.maximum(np.median(nb_d, axis=1, keepdims=True), 1e-6)
            w = np.exp(-0.5 * (nb_d / sig) ** 2)
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            pred = np.sum(w * ym[nb_i], axis=1)
            ss_res = float(np.sum((ym - pred) ** 2))
            ss_tot = float(np.sum((ym - ym.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
            rho = float(stats.spearmanr(pred, ym).statistic)
            rows.append({
                "representation": rep,
                "n_clones": int(ok.sum()),
                "oof_knn_r2": round(r2, 4),
                "oof_knn_rho": round(rho, 4),
            })
    finally:
        get_uns(adata)["profiles"] = saved

    df = pd.DataFrame(rows)
    if verbose and not df.empty:
        log("representation comparison:\n" + df.to_string(index=False), verbose)
    return df
