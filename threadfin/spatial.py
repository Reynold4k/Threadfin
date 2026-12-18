"""Native spatial V(D)J clone-level analysis (``threadfin.sp``).

Spatial V(D)J platforms (55-um 10x Visium + PacBio/ONT, 10-um Curio Seeker /
Slide-seq + R2C2, Visium HD, Stereo-seq) map immune-receptor clones directly
onto intact tissue histology without requiring spatial coordinates as model
inputs. Two safeguards ensure receptor-blind spatial clone profiles capture
genuine in-tissue lymphocyte biology rather than technical artefacts:

1. **Strict dominant-clone assignment** (:func:`assign_dominant_clones`):
   assigns at most one productive clone per spatial spot or bead (by molecule
   or UMI count) so no spatial observation is ever duplicated across clones.
2. **Lineage-intrinsic within-panel renormalization**
   (:func:`prepare_spatial_embedding`): on multi-cell spots (e.g. 55-um Visium),
   restricting expression to externally defined non-IG lymphocyte-intrinsic
   genes and renormalizing strictly *within* that panel cancels spot-level
   bystander dilution (stroma, epithelium, T cells) before SVD/PCA. On
   near-single-cell arrays (<= 10 um), standard receptor-masked HVGs work
   directly.
3. **Zero-shared-spot physical co-localization**
   (:func:`spatial_colocalization`): tests whether distinct clones sharing
   *zero* spots or beads still co-localize physically in tissue above
   within-section permutations.
4. **3-D serial-section persistence** (:func:`cross_section_persistence`) and
   **multi-compartment bridging clone detection** (:func:`spatial_bridges`):
   quantify clonal continuity across serial slices and pinpoint clones bridging
   anatomical micro-environments (e.g. B-cell follicles to extrafollicular
   antibody-secreting zones).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from ._utils import ensure_actual, get_uns, h5ad_safe, log, perm_pvalue, require_obs, require_positive_int
from .pp import ig_gene_mask, prepare_embedding
from .profiles import clone_profiles, get_profiles

__all__ = [
    "assign_dominant_clones",
    "prepare_spatial_embedding",
    "spatial_colocalization",
    "cross_section_persistence",
    "spatial_bridges",
    "run_spatial",
]


def assign_dominant_clones(
    adata,
    receptor_df: pd.DataFrame,
    *,
    spot_key: str = "spot_id",
    clone_key: str = "clone_id",
    count_key: str | None = None,
    agg_cols: dict[str, str] | None = None,
    out_clone_key: str = "clone_id",
    min_spots: int = 1,
    verbose: bool = True,
):
    """Assign each spatial spot or bead to its single dominant clone (zero spot duplication).

    Parameters
    ----------
    adata
        Spatial AnnData (one row per spot or bead; ``obs_names`` match
        ``receptor_df[spot_key]``).
    receptor_df
        Long-format receptor molecule/contig/UMI table with columns ``spot_key``
        and ``clone_key`` (plus optional ``count_key`` for molecule/UMI weights).
    spot_key, clone_key
        Column names in ``receptor_df`` identifying the spatial barcode and clone.
    count_key
        Optional numeric column to sum per ``(spot, clone)`` pair; if ``None``,
        each row counts as 1 molecule/read. Ties are broken deterministically by
        lexicographic ``clone_key``.
    agg_cols
        Optional mapping ``{col: agg}`` of additional per-spot receptor columns
        to summarize for the winning clone (e.g. ``{"shm": "mean", "c_call": "mode"}``).
    out_clone_key
        ``adata.obs`` column receiving the dominant clone ID (``NaN`` if absent).
    min_spots
        If ``> 1``, set clones appearing in fewer than ``min_spots`` spots to ``NaN``.

    Returns
    -------
    DataFrame indexed by matched spot ID with ``clone_key`` and ``n_molecules``
    (also attached to ``adata.obs`` in place).
    """
    ensure_actual(adata, verbose)
    for col in (spot_key, clone_key):
        if col not in receptor_df.columns:
            raise KeyError(f"Column '{col}' not found in receptor_df.")
    df = receptor_df.dropna(subset=[spot_key, clone_key]).copy()
    df[spot_key] = df[spot_key].astype(str)
    df[clone_key] = df[clone_key].astype(str)
    obs_set = set(adata.obs_names.astype(str))
    df = df[df[spot_key].isin(obs_set)]
    if df.empty:
        raise ValueError(
            f"No '{spot_key}' entries in receptor_df matched adata.obs_names. "
            "Verify barcode formatting and section prefixes."
        )

    if count_key is not None and count_key in df.columns:
        df["_weight"] = pd.to_numeric(df[count_key], errors="coerce").fillna(1.0)
    else:
        df["_weight"] = 1.0

    grouped = df.groupby([spot_key, clone_key], as_index=False, observed=True)["_weight"].sum()
    grouped = grouped.rename(columns={"_weight": "n_molecules"})
    grouped = grouped.sort_values([spot_key, "n_molecules", clone_key], ascending=[True, False, True])
    dom = grouped.drop_duplicates(spot_key, keep="first").set_index(spot_key)

    if min_spots > 1:
        vc = dom[clone_key].value_counts()
        keep_cl = set(vc[vc >= min_spots].index)
        dom = dom[dom[clone_key].isin(keep_cl)].copy()

    # Optional extra aggregations restricted strictly to the dominant clone's records per spot
    if agg_cols:
        dom_keys = set(zip(dom.index.astype(str), dom[clone_key].astype(str)))
        sub = df[pd.Series(list(zip(df[spot_key], df[clone_key])), index=df.index).isin(dom_keys)]
        for col, fn in agg_cols.items():
            if col not in sub.columns:
                continue
            if fn == "mode":
                ser = sub.groupby(spot_key, observed=True)[col].agg(
                    lambda s: s.dropna().mode().iloc[0] if len(s.dropna()) else np.nan
                )
            elif fn == "mean":
                ser = pd.to_numeric(sub[col], errors="coerce").groupby(sub[spot_key]).mean()
            elif fn == "median":
                ser = pd.to_numeric(sub[col], errors="coerce").groupby(sub[spot_key]).median()
            else:
                ser = sub.groupby(spot_key, observed=True)[col].agg(fn)
            dom[col] = ser.reindex(dom.index)

    obs_idx = adata.obs_names.astype(str)
    adata.obs[out_clone_key] = dom[clone_key].reindex(obs_idx).values
    adata.obs[f"{out_clone_key}_molecules"] = dom["n_molecules"].reindex(obs_idx).values
    if agg_cols:
        for col in agg_cols:
            if col in dom.columns:
                adata.obs[col] = dom[col].reindex(obs_idx).values

    n_cl = int(dom[clone_key].nunique())
    n_ge2 = int((dom[clone_key].value_counts() >= 2).sum())
    log(
        f"spatial dominant clones: {len(dom):,} matched spots across {n_cl:,} clones "
        f"({n_ge2:,} clones with >= 2 spots; zero spot duplication).",
        verbose,
    )
    return dom


def prepare_spatial_embedding(
    adata,
    *,
    gene_panel: Sequence[str] | None = None,
    min_panel_umi: float = 5.0,
    counts_layer: str | None = None,
    n_top_genes: int = 2000,
    n_comps: int = 30,
    exclude_receptor_genes: bool = True,
    batch_key: str | None = None,
    integrate: str | None = None,
    key_added: str = "X_threadfin",
    random_state: int = 0,
    verbose: bool = True,
):
    """Build a receptor-blind expression embedding tailored for spatial V(D)J tissues.

    Two modes cover both multi-cell and near-single-cell spatial assays:

    * **Lineage-intrinsic panel mode** (``gene_panel`` provided — recommended
      for 55-um multi-cell Visium spots): removes all IG/TR genes from
      ``gene_panel``, computes per-spot panel UMI counts, renormalizes counts
      *strictly within the panel* (``log1p(1e4 * x / sum_panel)``) so spot-level
      bystander cell fraction cancels algebraically, standardizes per gene
      (clipped to ``[-10, 10]``), and projects onto ``n_comps`` PCs via SVD.
      Spots with panel UMI < ``min_panel_umi`` are flagged in
      ``adata.obs['threadfin_spatial_valid']`` (and assigned NaN rows in
      ``obsm[key_added]`` so downstream :func:`threadfin.tl.clone_profiles`
      cleanly excludes low-signal spots without mutating row order).
    * **Whole-transcriptome receptor-masked mode** (``gene_panel=None`` —
      recommended for <= 10-um near-single-cell arrays such as Curio Seeker or
      Visium HD): delegates to :func:`threadfin.pp.prepare_embedding` with all
      IG and TCR genes stripped.
    """
    ensure_actual(adata, verbose)
    require_positive_int(n_comps, "n_comps")

    if gene_panel is None:
        prepare_embedding(
            adata, counts_layer=counts_layer, batch_key=batch_key, n_top_genes=n_top_genes,
            n_comps=n_comps, exclude_receptor_genes=exclude_receptor_genes,
            integrate=integrate, key_added=key_added, random_state=random_state, verbose=verbose,
        )
        adata.obs["threadfin_spatial_valid"] = True
        return adata

    counts = adata.layers[counts_layer] if counts_layer else adata.X
    if counts is None:
        raise ValueError("No raw counts matrix found in adata.X (or counts_layer).")
    var_names = pd.Index(adata.var_names.astype(str))
    receptor = ig_gene_mask(var_names, constant=True, tr_genes=True)
    adata.var["threadfin_receptor_gene"] = receptor
    g2i = {g: i for i, g in enumerate(var_names)}

    clean_panel = []
    for g in dict.fromkeys(str(x) for x in gene_panel):
        idx = g2i.get(g)
        if idx is None:
            continue
        if exclude_receptor_genes and receptor[idx]:
            continue
        clean_panel.append(g)

    if len(clean_panel) < 5:
        raise ValueError(
            f"Only {len(clean_panel)} non-receptor genes from gene_panel matched adata.var_names (need >= 5)."
        )

    col_idx = [g2i[g] for g in clean_panel]
    sub = counts[:, col_idx]
    sub_dense = sub.toarray().astype(np.float64) if sp.issparse(sub) else np.asarray(sub, dtype=np.float64)
    panel_umi = sub_dense.sum(axis=1)
    valid = np.isfinite(panel_umi) & (panel_umi >= float(min_panel_umi))
    if int(valid.sum()) < 5:
        raise ValueError(
            f"Only {int(valid.sum())} spots pass min_panel_umi={min_panel_umi} across {len(clean_panel)} panel genes."
        )

    # Panel-internal renormalization cancels spot-level bystander cell fraction w_{s,B}
    denom = np.where(panel_umi > 0, panel_umi, 1.0)[:, None]
    x_norm = np.log1p(1e4 * sub_dense / denom)
    xv = x_norm[valid]
    mu = xv.mean(axis=0)
    sd = xv.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    xz = np.clip((xv - mu) / sd, -10.0, 10.0)

    n_c = int(min(n_comps, xz.shape[0] - 1, xz.shape[1]))
    u, s, vt = np.linalg.svd(xz, full_matrices=False)
    # Deterministic sign convention
    vt_k = vt[:n_c].copy()
    if n_c > 0:
        max_j = np.argmax(np.abs(vt_k), axis=1)
        sgn = np.sign(vt_k[np.arange(n_c), max_j])
        sgn[sgn == 0] = 1.0
        vt_k *= sgn[:, None]
    x_pc_valid = (xz @ vt_k.T).astype(np.float32)

    emb = np.full((adata.n_obs, n_c), np.nan, dtype=np.float32)
    emb[valid] = x_pc_valid
    adata.obsm[key_added] = emb
    adata.obs["threadfin_spatial_panel_umi"] = panel_umi
    adata.obs["threadfin_spatial_valid"] = valid
    get_uns(adata)["spatial_embedding"] = h5ad_safe({
        "mode": "lineage_intrinsic_panel",
        "n_panel_genes": int(len(clean_panel)),
        "panel_genes": list(clean_panel),
        "min_panel_umi": float(min_panel_umi),
        "n_valid_spots": int(valid.sum()),
        "n_comps": int(n_c),
        "key_added": key_added,
    })
    log(
        f"spatial B/lineage-intrinsic embedding: {len(clean_panel)} non-receptor genes, "
        f"{int(valid.sum()):,}/{adata.n_obs:,} spots >= {min_panel_umi:g} panel UMIs -> "
        f"obsm['{key_added}'] ({n_c} PCs).",
        verbose,
    )
    return adata


def spatial_colocalization(
    adata,
    *,
    coord_keys: tuple[str, str] = ("x_um", "y_um"),
    obsm_spatial_key: str | None = None,
    section_key: str | None = None,
    axis: int | str = 0,
    k: int = 10,
    n_perm: int = 1000,
    random_state: int = 0,
    verbose: bool = True,
) -> dict:
    """Zero-shared-spot physical spatial co-localization test of Threadfin clone profiles.

    For each tissue section independently, finds every clone's ``k`` physically
    nearest *distinct* clones sharing **zero** spots or beads, correlates each
    clone's within-section-demeaned Threadfin score (default: profile PC1) with
    the mean score of its ``k`` non-overlapping physical neighbours, and
    calibrates an exact one-sided upper-tail P value against ``n_perm``
    within-section permutations.

    This eliminates spot-sharing circularity and tests whether transcriptionally
    similar clones truly occupy the same physical tissue neighbourhoods without
    spatial coordinates ever entering profile construction.
    """
    from sklearn.neighbors import NearestNeighbors

    require_positive_int(k, "k")
    require_positive_int(n_perm, "n_perm")
    prof = get_profiles(adata)
    clone_key = prof["params"]["clone_key"]
    feats = prof["features"]
    table = prof["clone_table"]

    # Determine per-clone scalar axis score
    if isinstance(axis, str):
        if axis not in table.columns:
            raise KeyError(f"axis='{axis}' not found in clone_table columns.")
        score_ser = pd.to_numeric(table[axis], errors="coerce")
    else:
        F = feats.to_numpy(dtype=np.float64)
        Fc = F - F.mean(axis=0)
        u, s, _ = np.linalg.svd(Fc, full_matrices=False)
        ax_i = int(axis)
        if ax_i < 0 or ax_i >= u.shape[1]:
            raise IndexError(f"axis index {ax_i} out of range for {u.shape[1]} profile dimensions.")
        score_ser = pd.Series(u[:, ax_i] * s[ax_i], index=feats.index)

    # Extract spot coordinates
    if obsm_spatial_key is not None and obsm_spatial_key in adata.obsm:
        xy_all = np.asarray(adata.obsm[obsm_spatial_key], dtype=np.float64)[:, :2]
    elif coord_keys[0] in adata.obs.columns and coord_keys[1] in adata.obs.columns:
        xy_all = adata.obs[[coord_keys[0], coord_keys[1]]].to_numpy(dtype=np.float64)
    elif "spatial" in adata.obsm:
        xy_all = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
    else:
        raise KeyError(
            f"Spatial coordinates not found in adata.obs{list(coord_keys)} or adata.obsm['spatial']."
        )

    sec_vals = (
        adata.obs[section_key].astype(str).to_numpy()
        if section_key is not None and section_key in adata.obs.columns
        else np.repeat("section_0", adata.n_obs)
    )
    cl_vals = adata.obs[clone_key].astype(object).to_numpy()
    spot_ids = adata.obs_names.astype(str).to_numpy()
    score_map = score_ser.dropna().to_dict()

    # Build per-section clone centroids and spot sets (guaranteeing zero-shared-spot neighbours)
    sec_blocks = []
    for sec in pd.unique(sec_vals):
        m = (sec_vals == sec) & pd.notna(cl_vals) & np.isfinite(xy_all).all(axis=1)
        if not m.any():
            continue
        df_s = pd.DataFrame({
            "clone": pd.Series(cl_vals[m]).astype(str).values,
            "spot": spot_ids[m],
            "x": xy_all[m, 0],
            "y": xy_all[m, 1],
        })
        df_s = df_s[df_s["clone"].isin(score_map)]
        if df_s.empty:
            continue
        cent = df_s.groupby("clone", observed=True).agg(x=("x", "mean"), y=("y", "mean"))
        if len(cent) < k + 2:
            continue
        spot_sets = df_s.groupby("clone", observed=True)["spot"].apply(set).reindex(cent.index).tolist()
        coords = cent[["x", "y"]].to_numpy(dtype=np.float64)
        sc = np.array([score_map[c] for c in cent.index], dtype=np.float64)
        sc = sc - sc.mean()

        # Find k physically nearest distinct clones with ZERO shared spots
        n_s = len(cent)
        k_query = min(n_s, k + 20)
        _, idx_cand = NearestNeighbors(n_neighbors=k_query).fit(coords).kneighbors(coords)
        nb_mat = np.empty((n_s, k), dtype=np.int64)
        for i in range(n_s):
            si = spot_sets[i]
            picked = []
            for j in idx_cand[i]:
                if j == i:
                    continue
                if si.isdisjoint(spot_sets[j]):
                    picked.append(int(j))
                    if len(picked) == k:
                        break
            if len(picked) < k:
                # Fallback to exact full scan if >20 overlapping neighbours
                d_all = np.linalg.norm(coords - coords[i], axis=1)
                for j in np.argsort(d_all):
                    if j == i or int(j) in picked:
                        continue
                    if si.isdisjoint(spot_sets[j]):
                        picked.append(int(j))
                        if len(picked) == k:
                            break
            if len(picked) < k:
                raise ValueError(f"Section '{sec}' has fewer than k={k} zero-shared-spot neighbour clones.")
            nb_mat[i] = picked
        sec_blocks.append((sec, sc, nb_mat))

    if not sec_blocks:
        raise ValueError("No tissue section had enough profiled clones with valid coordinates.")

    obs_x = np.concatenate([b[1] for b in sec_blocks])
    obs_nb = np.concatenate([b[1][b[2]].mean(axis=1) for b in sec_blocks])
    obs_rho = float(stats.spearmanr(obs_x, obs_nb).statistic)

    rng = np.random.default_rng(random_state)
    null = np.empty(n_perm, dtype=np.float64)
    for p_i in range(n_perm):
        px_list, pnb_list = [], []
        for _, sc, nb_mat in sec_blocks:
            sp_sc = rng.permutation(sc)
            px_list.append(sp_sc)
            pnb_list.append(sp_sc[nb_mat].mean(axis=1))
        null[p_i] = float(stats.spearmanr(np.concatenate(px_list), np.concatenate(pnb_list)).statistic)

    pval = perm_pvalue(obs_rho, null, "greater")
    res = {
        "rho": obs_rho,
        "spearman_rho": obs_rho,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)) if n_perm > 1 else np.nan,
        "p_value": float(pval),
        "k": int(k),
        "n_perm": int(n_perm),
        "n_clones_tested": int(len(obs_x)),
        "n_sections": int(len(sec_blocks)),
    }
    get_uns(adata)["spatial_colocalization"] = h5ad_safe(res)
    log(
        f"zero-shared-spot {k}NN spatial co-localization: rho = {obs_rho:+.3f} "
        f"(null {res['null_mean']:+.3f}, P = {pval:.4g}, {len(obs_x):,} clone-sections).",
        verbose,
    )
    return res


def cross_section_persistence(
    adata,
    *,
    section_key: str = "section",
    sections: tuple[str, str] | None = None,
    clone_key: str | None = None,
    basis: str | None = None,
    representation: str = "hybrid",
    min_spots_per_section: int = 2,
    random_state: int = 0,
    verbose: bool = True,
) -> dict:
    """Test 3-D serial-section clonal persistence by fitting Threadfin independently per slice.

    Splits ``adata`` into two serial tissue sections, runs :func:`clone_profiles`
    completely independently on each slice (zero shared spots, zero shared PCA
    or profile fitting), aligns profile PC1 sign via shared-clone correlation,
    and returns Spearman ``rho``, ``p_value``, and per-clone comparison table.
    """
    ensure_actual(adata, verbose)
    require_obs(adata, section_key, context="cross_section_persistence")
    prof = get_uns(adata).get("profiles")
    clone_key = clone_key or (prof["params"]["clone_key"] if prof else "clone_id")
    basis = basis or (prof["params"]["basis"] if prof else "X_threadfin")
    require_obs(adata, clone_key, context="cross_section_persistence")

    uniq_sec = [str(x) for x in pd.unique(adata.obs[section_key].dropna())]
    if sections is None:
        if len(uniq_sec) < 2:
            raise ValueError(f"Need at least 2 sections in '{section_key}', found {uniq_sec}.")
        sec_a, sec_b = uniq_sec[0], uniq_sec[1]
    else:
        sec_a, sec_b = str(sections[0]), str(sections[1])

    a1 = adata[adata.obs[section_key].astype(str) == sec_a].copy()
    a2 = adata[adata.obs[section_key].astype(str) == sec_b].copy()

    p1 = clone_profiles(
        a1, clone_key=clone_key, basis=basis, context_key=None, donor_key=None,
        representation=representation, min_cells=min_spots_per_section,
        random_state=random_state, verbose=False,
    )
    p2 = clone_profiles(
        a2, clone_key=clone_key, basis=basis, context_key=None, donor_key=None,
        representation=representation, min_cells=min_spots_per_section,
        random_state=random_state, verbose=False,
    )
    shared = p1.index.intersection(p2.index)
    if len(shared) < 5:
        raise ValueError(
            f"Only {len(shared)} clones have >= {min_spots_per_section} spots in both '{sec_a}' and '{sec_b}'."
        )

    f1 = a1.uns["threadfin"]["profiles"]["features"].loc[shared].to_numpy(dtype=np.float64)
    f2 = a2.uns["threadfin"]["profiles"]["features"].loc[shared].to_numpy(dtype=np.float64)
    u1, s1, _ = np.linalg.svd(f1 - f1.mean(axis=0), full_matrices=False)
    u2, s2, _ = np.linalg.svd(f2 - f2.mean(axis=0), full_matrices=False)
    pc1_a = u1[:, 0] * s1[0]
    pc1_b = u2[:, 0] * s2[0]
    r_raw, p_val = stats.spearmanr(pc1_a, pc1_b)
    if r_raw < 0:
        pc1_b = -pc1_b
        r_raw = -r_raw

    df = pd.DataFrame({
        f"{sec_a}_pc1": pc1_a,
        f"{sec_b}_pc1": pc1_b,
        f"{sec_a}_n_spots": p1.loc[shared, "n_cells"].to_numpy(dtype=int),
        f"{sec_b}_n_spots": p2.loc[shared, "n_cells"].to_numpy(dtype=int),
    }, index=shared)
    res = {
        "sections": (sec_a, sec_b),
        "n_shared_clones": int(len(shared)),
        "rho": float(r_raw),
        "spearman_rho": float(r_raw),
        "p_value": float(p_val),
        "table": df,
    }
    get_uns(adata)["cross_section_persistence"] = h5ad_safe({k: v for k, v in res.items() if k != "table"})
    log(
        f"3-D serial-section persistence ({sec_a} <-> {sec_b}): "
        f"{len(shared):,} shared clones, Spearman rho = {r_raw:+.3f} (P = {p_val:.3e}).",
        verbose,
    )
    return res


def spatial_bridges(
    adata,
    compartment_key: str,
    *,
    clone_key: str | None = None,
    min_per_compartment: int = 1,
    trajectory_key: str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Identify multi-compartment spatial bridging clones and compare them with pure clones.

    Classifies every profiled clone into pure single-compartment clones versus
    **bridging clones** (clones with >= ``min_per_compartment`` spots in at least
    two distinct anatomical compartments in ``adata.obs[compartment_key]``),
    summarizes each clone's compartment counts and Threadfin PC1 / trajectory
    position, and attaches ``spatial_compartment_class`` to the clone table.
    """
    ensure_actual(adata, verbose)
    prof = get_profiles(adata)
    clone_key = clone_key or prof["params"]["clone_key"]
    require_obs(adata, clone_key, compartment_key, context="spatial_bridges")
    table = prof["clone_table"]
    feats = prof["features"]

    obs = adata.obs[[clone_key, compartment_key]].dropna().copy()
    obs["_c"] = obs[clone_key].astype(str)
    obs["_z"] = obs[compartment_key].astype(str)
    obs = obs[obs["_c"].isin(set(table.index.astype(str)))]

    ct = pd.crosstab(obs["_c"], obs["_z"]).reindex(table.index, fill_value=0)
    n_comp = (ct >= int(min_per_compartment)).sum(axis=1)
    is_bridge = n_comp >= 2
    maj = ct.idxmax(axis=1)
    comp_class = pd.Series(np.where(is_bridge, "Bridging", maj.astype(str)), index=table.index)

    # Profile PC1 for ordering
    F = feats.to_numpy(dtype=np.float64)
    u, s, _ = np.linalg.svd(F - F.mean(axis=0), full_matrices=False)
    pc1 = pd.Series(u[:, 0] * s[0], index=table.index)

    out = ct.copy()
    out.columns = [f"n_{c}" for c in out.columns]
    out["n_compartments"] = n_comp
    out["is_bridging"] = is_bridge
    out["compartment_class"] = comp_class
    out["n_spots"] = table["n_cells"]
    out["profile_pc1"] = pc1
    if "state_spread" in table.columns:
        out["state_spread"] = table["state_spread"]
    if trajectory_key is not None and trajectory_key in table.columns:
        out[trajectory_key] = table[trajectory_key]

    table["spatial_compartment_class"] = comp_class
    table["is_bridging"] = is_bridge
    out = out.sort_values(["is_bridging", "n_spots"], ascending=[False, False])
    log(
        f"spatial bridges ('{compartment_key}'): {int(is_bridge.sum()):,} bridging clones / "
        f"{len(out):,} profiled clones ({100.0 * is_bridge.mean():.1f}%).",
        verbose,
    )
    return out


def run_spatial(
    adata,
    *,
    receptor_df: pd.DataFrame | None = None,
    spot_key: str = "spot_id",
    clone_key: str = "clone_id",
    count_key: str | None = None,
    section_key: str | None = None,
    coord_keys: tuple[str, str] = ("x_um", "y_um"),
    obsm_spatial_key: str | None = None,
    gene_panel: Sequence[str] | None = None,
    min_panel_umi: float = 5.0,
    compartment_key: str | None = None,
    basis: str | None = None,
    representation: str = "hybrid",
    embed_method: str = "umap",
    n_perm_coherence: int = 300,
    n_perm_spatial: int = 1000,
    n_jobs: int | None = 1,
    random_state: int = 0,
    verbose: bool = True,
) -> dict:
    """One-call spatial V(D)J clone analysis workflow.

    Chains dominant-clone assignment (if ``receptor_df`` is provided),
    receptor-blind lineage-intrinsic spatial embedding, clone profiling
    (default ``representation="hybrid"``), section-stratified clonal coherence
    QC, clone embedding (Clone UMAP or FeatureMAP-GEX/GVA), zero-shared-spot
    physical co-localization testing, and optional bridging-clone & 3-D
    serial-section persistence checks.
    """
    from .programmes import embed_clones
    from .stats import clonal_coherence

    ensure_actual(adata, verbose)
    out: dict = {}
    if receptor_df is not None:
        out["dominant_clones"] = assign_dominant_clones(
            adata, receptor_df, spot_key=spot_key, clone_key=clone_key,
            count_key=count_key, out_clone_key=clone_key, verbose=verbose,
        )

    if basis is None:
        basis = "X_threadfin"
        prepare_spatial_embedding(
            adata, gene_panel=gene_panel, min_panel_umi=min_panel_umi,
            key_added=basis, random_state=random_state, verbose=verbose,
        )

    # Note: do NOT pass section_key as donor_key when clones span serial tissue sections!
    out["clones"] = clone_profiles(
        adata, clone_key=clone_key, basis=basis, context_key=None, donor_key=None,
        representation=representation, min_cells=2, random_state=random_state,
        n_jobs=n_jobs, verbose=verbose,
    )
    out["coherence"] = clonal_coherence(
        adata, strata_key=section_key, n_perm=n_perm_coherence,
        random_state=random_state, n_jobs=n_jobs, verbose=verbose,
    )
    out["embedding"] = embed_clones(
        adata, method=embed_method, random_state=random_state, n_jobs=n_jobs, verbose=verbose,
    )
    out["colocalization"] = spatial_colocalization(
        adata, coord_keys=coord_keys, obsm_spatial_key=obsm_spatial_key, section_key=section_key,
        n_perm=n_perm_spatial, random_state=random_state, verbose=verbose,
    )
    if compartment_key is not None and compartment_key in adata.obs.columns:
        out["bridges"] = spatial_bridges(adata, compartment_key, clone_key=clone_key, verbose=verbose)
    if section_key is not None and adata.obs[section_key].dropna().nunique() >= 2:
        try:
            out["cross_section"] = cross_section_persistence(
                adata, section_key=section_key, clone_key=clone_key, basis=basis,
                representation=representation, random_state=random_state, verbose=verbose,
            )
        except ValueError:
            out["cross_section"] = None
    return out
