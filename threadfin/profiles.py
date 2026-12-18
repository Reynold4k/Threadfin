"""Clone state profiles: variance components, multi-scale orthogonal kernel maps, and shrunken clone effects.

The model
---------
For cell ``i`` of clone ``c`` sampled in context ``s`` (a sample, donor or
batch), with expression embedding ``x_i`` (one row of e.g. a PCA), Threadfin
fits the one-way random-effects model, independently for every feature ``j``::

    x_ij = mu_sj + u_cj + e_ij,   u_cj ~ N(0, tau2_j),   e_ij ~ N(0, sigma2_j)

* ``mu_s`` is the context mean, estimated from *all* cells of the context, so
  a clone is described relative to the cells it was sampled with;
* ``tau2_j`` is the between-clone variance (shared within clones) and
  ``sigma2_j`` the within-clone variance;
* the **clonal intraclass correlation**
  ``ICC = sum(tau2) / sum(tau2 + sigma2)`` is the fraction of the variance of
  cell states (the expression embedding) explained by clone identity;
* each clone is represented by its BLUP (best linear unbiased predictor)
  ``u_c = lambda_c * (mean_i(x_i - mu_s) - m)``, with ``m`` the mean of the
  centred cells of all profiled clones and
  ``lambda_cj = n_c tau2_j / (n_c tau2_j + sigma2_j)``. Small clones are
  shrunk towards the average profile, expanded clones keep their own profile, and
  expression directions without clonal signal (``tau2_j = 0``) drop out;
* a clone's **reliability** is the tau2-weighted mean of ``lambda_cj``
  (Spearman-Brown): the expected squared correlation between the estimated
  and the true clone profile.

Representations
---------------
* ``representation="hybrid"`` (default in :func:`threadfin.run` since v1.0.0):
  combines the exact shrunken first-moment position (mean BLUP in cell-state
  space) with multi-scale **Orthogonal Random Fourier Features** (ORF; Yu et al.,
  NeurIPS 2016) at two bandwidths (``sigma`` and ``0.5 * sigma``, unsmoothed by
  default). This yields near-deterministic seed stability, preserves exact linear
  gene/state interpretability on unimodal axes, and resolves multi-state /
  bimodal bridging clones cleanly without k-NN blurring overhead.
* ``representation="kernel"``: Gaussian random Fourier features (Rahimi & Recht
  2007) with optional neighbour smoothing, retained for full compatibility with
  published kernel-only workflows.
* ``representation="mean"``: exact shrunken centroid BLUP in cell-state space.

Variance components use the moment (ANOVA) estimators of the unbalanced
one-way design (Searle, Casella & McCulloch 1992, ch. 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ._utils import (
    codes,
    ensure_actual,
    get_basis,
    get_uns,
    log,
    require_complete_groups,
    require_obs,
    require_positive_int,
)

PROFILE_KEY = "profiles"
VALID_REPRESENTATIONS = ("mean", "kernel", "hybrid")


# --------------------------------------------------------------------------- variance components


@dataclass
class VarianceComponents:
    """Moment estimates of the one-way random-effects model, per feature."""

    sigma2: np.ndarray
    tau2: np.ndarray
    n0: float
    n_clones: int
    n_cells: int
    grand_mean: np.ndarray = field(repr=False)

    @property
    def icc_per_feature(self) -> np.ndarray:
        """ICC of each feature (e.g. each principal component)."""
        tot = self.tau2 + self.sigma2
        return np.divide(self.tau2, tot, out=np.zeros_like(tot), where=tot > 0)

    @property
    def icc(self) -> float:
        """Pooled clonal ICC: share of total variance explained by clone."""
        tot = float(np.sum(self.tau2 + self.sigma2))
        return float(np.sum(self.tau2) / tot) if tot > 0 else 0.0

    def shrinkage(self, n) -> np.ndarray:
        """Shrinkage factors ``lambda`` for clone sizes ``n``: ``(len(n), n_features)``."""
        n = np.asarray(n, dtype=float)[:, None]
        num = n * self.tau2[None, :]
        den = num + self.sigma2[None, :]
        return np.divide(num, den, out=np.zeros_like(num), where=den > 0)

    def reliability(self, n) -> np.ndarray:
        """tau2-weighted mean shrinkage (Spearman-Brown reliability) per clone."""
        lam = self.shrinkage(n)
        total = self.tau2.sum()
        w = self.tau2 / total if total > 0 else np.zeros_like(self.tau2)
        return lam @ w

    def min_cells_for(self, target: float = 0.5) -> int:
        """Smallest size reaching the actual feature-weighted reliability.

        The pooled-ICC Spearman–Brown shortcut is not valid when features
        have different noise-to-signal ratios. Return int32 max if no
        finite supported size reaches the target.
        """
        if not np.isfinite(target) or not 0 < target < 1:
            raise ValueError("target must be finite and strictly between 0 and 1.")
        limit = int(np.iinfo(np.int32).max)
        if self.tau2.sum() <= 0:
            return limit
        hi = 1
        while self.reliability([hi])[0] < target and hi < limit:
            hi = min(2 * hi, limit)
        if self.reliability([hi])[0] < target:
            return limit
        lo = 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.reliability([mid])[0] >= target:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def as_dict(self) -> dict:
        """Plain dict (numpy arrays) suitable for ``adata.uns``."""
        return {
            "icc": self.icc,
            "sigma2": np.asarray(self.sigma2),
            "tau2": np.asarray(self.tau2),
            "icc_per_feature": self.icc_per_feature,
            "n0": float(self.n0),
            "n_clones": int(self.n_clones),
            "n_cells": int(self.n_cells),
        }


def variance_components(residuals: np.ndarray, clone_codes: np.ndarray) -> VarianceComponents:
    """ANOVA estimators of ``sigma2`` and ``tau2`` from clones with >= 2 cells."""
    cc = np.asarray(clone_codes)
    ok = cc >= 0
    sizes = np.bincount(cc[ok]) if ok.any() else np.array([], dtype=int)
    multi = np.flatnonzero(sizes >= 2)
    if multi.size < 2:
        raise ValueError("Need at least two clones with >= 2 cells to estimate variance components.")
    remap = -np.ones(sizes.size, dtype=np.int64)
    remap[multi] = np.arange(multi.size)
    g = np.where(ok, remap[np.where(ok, cc, 0)], -1)
    keep = g >= 0
    r, g = residuals[keep], g[keep]
    n_clones = multi.size
    n_c = np.bincount(g, minlength=n_clones).astype(float)
    n_total = float(n_c.sum())

    member = sp.csr_matrix((np.ones(g.size), (g, np.arange(g.size))), shape=(n_clones, g.size))
    sums = np.asarray(member @ r)
    means = sums / n_c[:, None]
    grand = r.mean(axis=0)
    ss_raw = np.einsum("ij,ij->j", r, r)
    ss_between_raw = np.einsum("c,cj->j", n_c, means**2)
    ss_within = ss_raw - ss_between_raw
    ss_between = ss_between_raw - n_total * grand**2
    ms_within = np.maximum(ss_within, 0.0) / (n_total - n_clones)
    ms_between = np.maximum(ss_between, 0.0) / (n_clones - 1)
    n0 = (n_total - float(np.sum(n_c**2)) / n_total) / (n_clones - 1)
    tau2 = np.maximum((ms_between - ms_within) / n0, 0.0)
    return VarianceComponents(
        sigma2=ms_within, tau2=tau2, n0=float(n0), n_clones=int(n_clones),
        n_cells=int(n_total), grand_mean=grand,
    )


# --------------------------------------------------------------------------- feature maps


def _center_by(x: np.ndarray, ctx: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """Subtract each context's mean (cells with no context: the global mean)."""
    n_ctx = int(ctx.max()) + 1 if (ctx >= 0).any() else 0
    valid = (ctx >= 0) & finite
    if n_ctx <= 1 and valid.all():
        return x - x.mean(axis=0, keepdims=True)
    member = sp.csr_matrix((np.ones(valid.sum()), (ctx[valid], np.flatnonzero(valid))), shape=(n_ctx, x.shape[0]))
    cnt = np.asarray(member.sum(axis=1)).ravel()
    mu = np.asarray(member @ x) / np.maximum(cnt, 1)[:, None]
    fallback = x[finite].mean(axis=0)
    return x - np.where((ctx >= 0)[:, None], mu[np.maximum(ctx, 0)], fallback)


def neighbour_average(x: np.ndarray, k: int, random_state: int = 0, n_jobs: int = 1) -> np.ndarray:
    """Average every cell with its ``k`` nearest cells (itself included).

    The neighbours are exact (scikit-learn) up to 50,000 cells; above, they come
    from pynndescent's approximate search, and a cell for which it finds fewer
    than ``k`` neighbours gets its exact neighbours. Parallelized via ``n_jobs``.
    """
    from sklearn.neighbors import NearestNeighbors

    n = x.shape[0]
    k = int(min(k, n))
    nj = int(n_jobs) if n_jobs and n_jobs != 0 else 1
    if n > 50_000:
        from pynndescent import NNDescent

        idx = NNDescent(x, n_neighbors=k, random_state=random_state, n_jobs=nj).neighbor_graph[0]
        short = (idx < 0).any(axis=1)
        if short.any():
            idx = idx.copy()
            idx[short] = NearestNeighbors(n_neighbors=k, n_jobs=nj).fit(x).kneighbors(x[short], return_distance=False)
    else:
        idx = NearestNeighbors(n_neighbors=k, n_jobs=nj).fit(x).kneighbors(x, return_distance=False)
    out = np.zeros_like(x)
    for j in range(k):
        out += x[idx[:, j]]
    return out / k


def median_bandwidth(x: np.ndarray, n_sample: int = 2000, rng=None) -> float:
    """Median distance between random pairs of cells (Gretton et al. 2012)."""
    rng = rng or np.random.default_rng(0)
    n = x.shape[0]
    idx = rng.choice(n, size=min(n, n_sample), replace=False)
    d = np.linalg.norm(x[idx] - x[rng.permutation(idx)], axis=1)
    return float(np.median(d[d > 0])) if np.any(d > 0) else 1.0


def local_bandwidth(x: np.ndarray, k: int = 30, n_sample: int = 2000, rng=None, n_jobs: int = 1) -> float:
    """Kernel bandwidth from the typical distance to a cell's k-th neighbour."""
    from sklearn.neighbors import NearestNeighbors

    rng = rng or np.random.default_rng(0)
    n = x.shape[0]
    idx = rng.choice(n, size=min(n, n_sample), replace=False)
    k = int(min(k, n - 1))
    nj = int(n_jobs) if n_jobs and n_jobs != 0 else 1
    dist = NearestNeighbors(n_neighbors=k + 1, n_jobs=nj).fit(x).kneighbors(x[idx])[0][:, -1]
    bw = float(np.median(dist))
    return bw if bw > 0 else 1.0


def _random_fourier_features(
    x: np.ndarray, n_features: int, bandwidth: float, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Gaussian-kernel random Fourier features with the given bandwidth."""
    p = x.shape[1]
    w = rng.normal(0.0, 1.0 / bandwidth, size=(p, n_features))
    phase = rng.uniform(0.0, 2 * np.pi, size=n_features)
    return np.sqrt(2.0 / n_features) * np.cos(x @ w + phase), bandwidth


def _orthogonal_random_matrix(p: int, m: int, bandwidth: float, rng: np.random.Generator) -> np.ndarray:
    """Orthogonal Random Features weight matrix (Yu et al., NeurIPS 2016) of shape ``(p, m)``.

    Stacks QR-orthogonalized Gaussian blocks scaled by chi(p) radii, strictly
    reducing Monte-Carlo approximation variance compared to i.i.d. RFFs while
    remaining an exact unbiased estimator of the Gaussian RBF kernel.
    """
    n_blocks = int(np.ceil(m / p))
    blocks = []
    for _ in range(n_blocks):
        g = rng.standard_normal((p, p))
        q, r = np.linalg.qr(g)
        # Fix QR sign ambiguity for Haar uniformity
        sgn = np.sign(np.diag(r))
        sgn[sgn == 0] = 1.0
        q = q * sgn[None, :]
        radii = np.sqrt(rng.chisquare(df=p, size=p))
        blocks.append((q * radii[None, :]) / bandwidth)
    return np.hstack(blocks)[:, :m]


def _multiscale_orf_features(
    x: np.ndarray, n_features: int, bandwidth: float, rng: np.random.Generator, scales: tuple[float, ...] = (1.0, 0.5)
) -> np.ndarray:
    """Multi-scale Orthogonal Random Fourier Features across ``scales * bandwidth``.

    Combining a macro bandwidth (``1.0 * sigma``) with a sharp sub-state
    bandwidth (``0.5 * sigma``) preserves smooth global continua while resolving
    bimodal mixtures and multi-compartment bridging clones.
    """
    p = x.shape[1]
    n_scales = len(scales)
    counts = [n_features // n_scales] * n_scales
    for i in range(n_features - sum(counts)):
        counts[i] += 1
    parts = []
    for m_k, sc in zip(counts, scales):
        if m_k <= 0:
            continue
        w = _orthogonal_random_matrix(p, m_k, bandwidth * sc, rng)
        phase = rng.uniform(0.0, 2 * np.pi, size=m_k)
        parts.append(np.sqrt(2.0 / n_features) * np.cos(x @ w + phase))
    return np.hstack(parts)


def _fast_svd_reduce(feats: np.ndarray, n_components: int) -> tuple[np.ndarray, dict]:
    """Column-centred PCA of ``(n_clones, n_features)`` via fast Gram/covariance eigendecomposition.

    Equivalent to ``np.linalg.svd(feats - raw_mean, full_matrices=False)`` up to
    axis sign flips, and 5-15x faster when ``n_clones >> n_features`` or vice versa.
    """
    raw_mean = feats.mean(axis=0)
    xc = feats - raw_mean
    n, p = xc.shape
    if n >= p:
        cov = xc.T @ xc
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals = np.maximum(evals[order], 0.0)
        vt = evecs[:, order].T
        s = np.sqrt(evals)
        k = int(min(n_components, int((s > 1e-12).sum())))
        vt_k = vt[:k].copy()
        # Deterministic sign convention (largest-magnitude entry positive)
        if k > 0:
            max_idx = np.argmax(np.abs(vt_k), axis=1)
            signs = np.sign(vt_k[np.arange(k), max_idx])
            signs[signs == 0] = 1.0
            vt_k *= signs[:, None]
        proj = xc @ vt_k.T
        return proj, {"components": vt_k, "raw_mean": raw_mean}
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = int(min(n_components, int((s > 1e-12).sum())))
    vt_k = vt[:k].copy()
    if k > 0:
        max_idx = np.argmax(np.abs(vt_k), axis=1)
        signs = np.sign(vt_k[np.arange(k), max_idx])
        signs[signs == 0] = 1.0
        vt_k *= signs[:, None]
    proj = xc @ vt_k.T
    return proj, {"components": vt_k, "raw_mean": raw_mean}


def _fast_clone_group_stats(
    clone_codes: np.ndarray,
    group_series: pd.Series,
    n_clones_all: int,
    *,
    require_unique: bool = False,
    clone_index: pd.Index | None = None,
    donor_key: str | None = None,
    clone_key: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized O(N log N) modal value and nunique per clone (replaces slow pandas groupby.agg(modal)).

    Returns ``(modal_label_per_clone, nunique_per_clone)`` aligned to ``0..n_clones_all-1``.
    """
    g_codes, g_index = codes(group_series)
    valid = (clone_codes >= 0) & (g_codes >= 0)
    n_unique = np.zeros(n_clones_all, dtype=np.int64)
    modal_codes = np.full(n_clones_all, -1, dtype=np.int64)
    if not valid.any():
        return np.full(n_clones_all, "", dtype=object), n_unique

    cc = clone_codes[valid]
    gc = g_codes[valid]
    # Pack (clone_code, group_code) into sorted pairs to count runs in pure NumPy
    order = np.lexsort((gc, cc))
    cc_s = cc[order]
    gc_s = gc[order]
    # Run boundaries for distinct (clone, group) pairs
    diff_pair = np.empty(cc_s.size, dtype=bool)
    diff_pair[0] = True
    diff_pair[1:] = (cc_s[1:] != cc_s[:-1]) | (gc_s[1:] != gc_s[:-1])
    starts = np.flatnonzero(diff_pair)
    pair_cc = cc_s[starts]
    pair_gc = gc_s[starts]
    pair_cnt = np.diff(np.append(starts, cc_s.size))

    # Count distinct groups per clone
    n_unique = np.bincount(pair_cc, minlength=n_clones_all).astype(np.int64)
    if require_unique and (n_unique > 1).any():
        bad = np.flatnonzero(n_unique > 1)
        first_bad = str(clone_index[bad[0]]) if clone_index is not None else str(bad[0])
        raise ValueError(
            f"{len(bad):,} clone id(s) occur in more than one donor (e.g. {first_bad!r}). A clone belongs to one "
            f"individual: call clones within donors, or make the ids donor-private, e.g. "
            f"adata.obs['{clone_key}'] = (adata.obs['{donor_key}'].astype(str) + '|' + "
            f"adata.obs['{clone_key}'].astype(str)).where(adata.obs['{clone_key}'].notna())"
        )

    # Modal group per clone (highest count; ties broken deterministically by smallest group code)
    # Sort pairs by (pair_cc ascending, pair_cnt descending, pair_gc ascending) and take first per clone
    m_ord = np.lexsort((pair_gc, -pair_cnt, pair_cc))
    pcc_m = pair_cc[m_ord]
    pgc_m = pair_gc[m_ord]
    first_c = np.empty(pcc_m.size, dtype=bool)
    first_c[0] = True
    first_c[1:] = pcc_m[1:] != pcc_m[:-1]
    modal_codes[pcc_m[first_c]] = pgc_m[first_c]

    g_labels = g_index.astype(str).to_numpy(dtype=object)
    modal_labels = np.where(modal_codes >= 0, g_labels[np.maximum(modal_codes, 0)], "")
    return modal_labels, n_unique


def _clone_state_spread(resid_x: np.ndarray, clone_codes: np.ndarray, n_clones_all: int) -> np.ndarray:
    """Unbiased within-clone RMS transcriptional spread normalized by context spread.

    Returns a length-``n_clones_all`` array: 0 indicates identical sister cells,
    ~1 indicates a clone spanning the full variance of its sampling context,
    and >1 indicates strongly divergent / multi-compartment bridging clones.
    """
    ok = clone_codes >= 0
    spread = np.full(n_clones_all, np.nan, dtype=np.float64)
    if not ok.any():
        return spread
    g = clone_codes[ok]
    r = resid_x[ok]
    member = sp.csr_matrix((np.ones(g.size), (g, np.arange(g.size))), shape=(n_clones_all, g.size))
    n_c = np.asarray(member.sum(axis=1)).ravel()
    sums = np.asarray(member @ r)
    sq_sums = np.asarray(member @ (r * r)).sum(axis=1)
    # Sum of squared deviations from clone mean: sum(||x||^2) - ||sum(x)||^2 / n_c
    mean_sq_norm = np.sum(sums * sums, axis=1) / np.maximum(n_c, 1.0)
    ss_within = np.maximum(sq_sums - mean_sq_norm, 0.0)
    ctx_var = float(np.mean(np.sum(resid_x * resid_x, axis=1)))
    if ctx_var <= 1e-12:
        return np.zeros(n_clones_all, dtype=np.float64)
    multi = n_c >= 2
    spread[multi] = np.sqrt((ss_within[multi] / (n_c[multi] - 1.0)) / ctx_var)
    return spread


# --------------------------------------------------------------------------- model object


class ProfileModel:
    """Context-centred cell features plus the fitted variance components.

    It holds cell-level matrices, so it is not stored in ``adata``; it is
    rebuilt on demand from the parameters saved by :func:`clone_profiles`
    (see :func:`model_from_adata`).
    """

    def __init__(self, residuals, clone_codes, clone_index, context_codes, vc, params, resid_mean=None):
        self.residuals = residuals
        self.clone_codes = clone_codes
        self.clone_index = clone_index
        self.context_codes = context_codes
        self.vc = vc
        self.params = params
        self.resid_mean = resid_mean  # unsmoothed context-centred cell coordinates for state_spread

    def group_blups(self, group_codes: np.ndarray, n_groups: int, weights: np.ndarray | None = None):
        """BLUPs for any grouping of cells (clones, time snapshots, bootstraps)."""
        g = np.asarray(group_codes)
        ok = np.flatnonzero(g >= 0)
        w = np.ones(g.size) if weights is None else np.asarray(weights, dtype=float)
        member = sp.csr_matrix((w[ok], (g[ok], ok)), shape=(n_groups, g.size))
        sums = np.asarray(member @ self.residuals)
        n_eff = np.asarray(member.sum(axis=1)).ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            means = sums / n_eff[:, None]
        means = np.nan_to_num(means - self.vc.grand_mean[None, :])
        blup = self.vc.shrinkage(n_eff) * means
        return blup, n_eff, self.vc.reliability(n_eff)


def _input_fingerprint(adata, basis, clone_key, context_key, donor_key=None):
    """Bind saved projections to their cells, groups and numeric coordinates."""
    digest = hashlib.sha256(np.ascontiguousarray(get_basis(adata, basis)).tobytes())
    columns = list(dict.fromkeys([clone_key] + [k for k in (context_key, donor_key) if k]))
    digest.update(pd.util.hash_pandas_object(adata.obs[columns], index=True).to_numpy().tobytes())
    return digest.hexdigest()


def build_model(
    adata,
    *,
    clone_key: str = "clone_id",
    basis: str = "X_pca",
    context_key: str | None = None,
    representation: str = "mean",
    n_features: int = 256,
    bandwidth: float | str = "median",
    smooth: int = 0,
    hybrid_weight: float = 0.5,
    random_state: int = 0,
    feature_rng_state: str | None = None,
    n_jobs: int = 1,
    _input_sha256: str | None = None,
) -> ProfileModel:
    """Build the profile model: features, context centring, variance components."""
    require_obs(adata, clone_key, context_key, context="clone profiles")
    require_complete_groups(adata, context_key, context="clone profiles")
    require_positive_int(n_features, "n_features")
    if isinstance(smooth, (bool, np.bool_)) or not isinstance(smooth, (int, np.integer)) or smooth < 0:
        raise ValueError("smooth must be a non-negative integer.")
    if representation not in VALID_REPRESENTATIONS:
        raise ValueError(f"representation must be one of {VALID_REPRESENTATIONS}, got {representation!r}.")
    x = get_basis(adata, basis)
    finite = np.isfinite(x).all(axis=1)
    if not finite.all():
        x = np.where(finite[:, None], x, 0.0)
    params = {
        "clone_key": clone_key,
        "basis": basis,
        "context_key": context_key,
        "representation": representation,
        "n_features": int(n_features),
        "input_sha256": _input_sha256 or _input_fingerprint(adata, basis, clone_key, context_key),
        "smooth": int(smooth),
        "random_state": int(random_state),
    }

    if context_key is not None:
        ctx, _ = codes(adata.obs[context_key])
    else:
        ctx = np.zeros(adata.n_obs, dtype=np.int64)

    # 1) remove each context's mean, so a clone is compared with the cells it was sampled with
    resid_unsmoothed = _center_by(x, ctx, finite)
    resid = resid_unsmoothed
    rng = np.random.default_rng(random_state)
    if representation in ("kernel", "hybrid"):
        if bandwidth is None or bandwidth == "median":
            bandwidth = median_bandwidth(resid[finite], rng=rng)
        elif bandwidth == "local":
            bandwidth = local_bandwidth(resid[finite], rng=rng, n_jobs=n_jobs)
    if smooth and smooth > 1:
        resid = np.where(
            finite[:, None],
            neighbour_average(np.where(finite[:, None], resid, 0.0), smooth, random_state, n_jobs=n_jobs),
            0.0,
        )

    clone_codes, clone_index = codes(adata.obs[clone_key])
    clone_codes = np.where(finite, clone_codes, -1)

    # 2) feature maps
    if representation == "kernel":
        if not np.isfinite(float(bandwidth)) or float(bandwidth) <= 0:
            raise ValueError("bandwidth must be finite and positive.")
        if feature_rng_state is not None:
            rng.bit_generator.state = json.loads(feature_rng_state)
        params["feature_rng_state"] = json.dumps(rng.bit_generator.state, sort_keys=True)
        feats, bw = _random_fourier_features(resid, n_features, float(bandwidth), rng)
        params["bandwidth"] = bw
        resid = _center_by(feats, ctx, finite)
        vc = variance_components(resid, clone_codes)
        return ProfileModel(resid, clone_codes, clone_index, ctx, vc, params, resid_mean=resid_unsmoothed)

    if representation == "hybrid":
        if not np.isfinite(float(bandwidth)) or float(bandwidth) <= 0:
            raise ValueError("bandwidth must be finite and positive.")
        if not 0.0 <= float(hybrid_weight) <= 1.0:
            raise ValueError("hybrid_weight must be between 0 and 1.")
        if feature_rng_state is not None:
            rng.bit_generator.state = json.loads(feature_rng_state)
        params["feature_rng_state"] = json.dumps(rng.bit_generator.state, sort_keys=True)
        params["bandwidth"] = float(bandwidth)
        params["hybrid_weight"] = float(hybrid_weight)
        params["n_mean_dims"] = int(resid.shape[1])

        # Block A: exact first-moment coordinates (mean space)
        vc_mean = variance_components(resid, clone_codes)
        scale_mean = float(np.sqrt(max(vc_mean.tau2.sum(), 1e-12)))

        # Block B: multi-scale Orthogonal Random Fourier Features (macro + sharp scales)
        orf = _multiscale_orf_features(resid, n_features, float(bandwidth), rng, scales=(1.0, 0.5))
        orf = _center_by(orf, ctx, finite)
        vc_orf = variance_components(orf, clone_codes)
        scale_orf = float(np.sqrt(max(vc_orf.tau2.sum(), 1e-12)))

        # Variance-balanced concatenation: w_mean = sqrt(1 - alpha), w_orf = sqrt(alpha)
        alpha = float(hybrid_weight)
        w_m = np.sqrt(1.0 - alpha) / scale_mean
        w_k = np.sqrt(alpha) / scale_orf
        combined = np.hstack([resid * w_m, orf * w_k])
        params["hybrid_scales"] = [float(w_m), float(w_k)]
        vc = variance_components(combined, clone_codes)
        return ProfileModel(combined, clone_codes, clone_index, ctx, vc, params, resid_mean=resid_unsmoothed)

    # representation == "mean"
    vc = variance_components(resid, clone_codes)
    return ProfileModel(resid, clone_codes, clone_index, ctx, vc, params, resid_mean=resid_unsmoothed)


# --------------------------------------------------------------------------- public API


def clone_profiles(
    adata,
    *,
    clone_key: str = "clone_id",
    basis: str = "X_pca",
    context_key: str | None = None,
    donor_key: str | None = None,
    representation: str = "mean",
    n_features: int | None = None,
    n_components: int = 30,
    bandwidth: float | str = "median",
    smooth: int | None = None,
    hybrid_weight: float = 0.5,
    min_cells: int = 2,
    random_state: int = 0,
    n_jobs: int | None = 1,
    verbose: bool = True,
) -> pd.DataFrame:
    """Estimate a shrunken, context-adjusted state profile for every clone.

    Parameters
    ----------
    adata
        AnnData with ``obs[clone_key]`` and an expression embedding.
    clone_key
        ``obs`` column with clone ids (missing = no receptor/barcode).
    basis
        ``obsm`` key of the embedding. Use a receptor-blind embedding built
        without immunoglobulin/TCR genes (:func:`threadfin.pp.prepare_embedding`).
    context_key
        ``obs`` column of sampling contexts whose mean is removed before
        profiling (e.g. sample, or donor x timepoint). Choose *nuisance*
        strata only: biology you want to compare between clones (tissue,
        sort gate, infection status) must not be a context.
    donor_key
        Optional donor column, recorded per clone for stratified tests.
    representation
        ``"hybrid"`` (default in :func:`threadfin.run` since v1.0.0: exact
        shrunken first-moment coordinates combined with multi-scale Orthogonal
        Random Fourier Features, unsmoothed by default), ``"kernel"`` (shrunken
        Gaussian RFF kernel mean embedding), or ``"mean"`` (shrunken centroid).
    n_features
        Number of Fourier features (default ``512`` for ``"hybrid"``, ``256``
        for ``"kernel"``).
    n_components
        Principal components kept for ``"hybrid"`` and ``"kernel"`` profiles.
    bandwidth
        Kernel bandwidth: ``"median"`` (median pairwise distance), ``"local"``
        (30th-neighbour distance), or a positive number.
    smooth
        Average each cell with its ``smooth`` nearest cells before profiling.
        Default: ``0`` for ``"hybrid"`` and ``"mean"``, ``15`` for ``"kernel"``.
    hybrid_weight
        Relative variance weight on the multi-scale ORF distributional block vs
        the exact first-moment block when ``representation="hybrid"`` (default ``0.5``).
    min_cells
        Clones with fewer cells are not profiled (default ``2``; never filter on
        reliability).
    n_jobs
        Parallel threads/processes for optional neighbour smoothing (``-1``: all
        available cores).

    Returns
    -------
    Clone table (one row per profiled clone) with ``n_cells``, ``reliability``,
    ``state_spread``, ``bridging_score`` (when nonlinear features are present),
    and, when available, ``donor`` and ``n_contexts``.
    Profiles and model parameters go to ``adata.uns['threadfin']['profiles']``.
    """
    from .maptune import resolve_n_jobs

    ensure_actual(adata, verbose)
    require_obs(adata, clone_key, context="clone profiling")
    require_complete_groups(adata, context_key, donor_key, context="clone profiling")
    if representation not in VALID_REPRESENTATIONS:
        raise ValueError(f"representation must be one of {VALID_REPRESENTATIONS}, got {representation!r}.")
    require_positive_int(min_cells, "min_cells")
    require_positive_int(n_components, "n_components")
    nj = resolve_n_jobs(n_jobs)

    if n_features is None:
        n_features = 512 if representation == "hybrid" else 256
    if smooth is None:
        smooth = 15 if representation == "kernel" else 0

    # Fast validation of clone IDs and string uniqueness
    raw_cl = adata.obs[clone_key]
    labels = pd.Index(pd.unique(raw_cl.dropna()))
    if not labels.astype(str).is_unique:
        raise ValueError("clone ids must remain unique when converted to strings.")

    as_text = labels.astype(str)
    looks_missing = as_text.str.fullmatch(r"(?:.*\|)?(?:nan|NaN|None|none|NA|<NA>|)")
    if looks_missing.any():
        import warnings

        bad_vals = set(as_text[looks_missing])
        n_bad = int(raw_cl.dropna().astype(str).isin(bad_vals).sum())
        warnings.warn(
            f"{n_bad:,} cells have a clone id that looks like a missing value (e.g. "
            f"{as_text[looks_missing][0]!r}); they are treated as one clone per id. If these cells have no "
            f"clone, set their adata.obs['{clone_key}'] to NaN.", UserWarning, stacklevel=2,
        )

    # Single fingerprint covering all relevant columns
    fp = _input_fingerprint(adata, basis, clone_key, context_key, donor_key)
    model = build_model(
        adata, clone_key=clone_key, basis=basis, context_key=context_key,
        representation=representation, n_features=n_features, bandwidth=bandwidth,
        smooth=smooth, hybrid_weight=hybrid_weight, random_state=random_state,
        n_jobs=nj, _input_sha256=fp,
    )

    n_all = len(model.clone_index)
    # Vectorized donor uniqueness check + modal donor (replaces 20-35s pandas groupby!)
    donor_all = None
    if donor_key is not None:
        require_obs(adata, donor_key)
        donor_all, _ = _fast_clone_group_stats(
            model.clone_codes, adata.obs[donor_key], n_all,
            require_unique=True, clone_index=model.clone_index,
            donor_key=donor_key, clone_key=clone_key,
        )
    nctx_all = None
    if context_key is not None:
        _, nctx_all = _fast_clone_group_stats(
            model.clone_codes, adata.obs[context_key], n_all, require_unique=False,
        )

    blup, n_eff, rel = model.group_blups(model.clone_codes, n_all)
    keep = n_eff >= min_cells
    if keep.sum() < 3:
        raise ValueError(
            f"Only {int(keep.sum())} clones have >= {min_cells} cells; Threadfin needs at least 3 "
            "expanded clones to estimate clone profiles. Include more BCR-matched cells, lower "
            "min_cells when scientifically appropriate, or use a larger dataset."
        )
    ids = pd.Index(model.clone_index[keep].astype(str), name=clone_key)
    feats = blup[keep]
    names = [f"f{j}" for j in range(feats.shape[1])]
    reduction = None

    # Compute interpretable within-clone spread and bridging score
    spread_all = _clone_state_spread(model.resid_mean, model.clone_codes, n_all)
    state_spread = spread_all[keep]
    bridging_score = None
    if representation == "hybrid":
        d_m = int(model.params["n_mean_dims"])
        mean_norm = np.linalg.norm(feats[:, :d_m], axis=1)
        orf_norm = np.linalg.norm(feats[:, d_m:], axis=1)
        # Excess distributional energy relative to linear position + transcriptional spread
        bridging_score = (orf_norm / np.maximum(mean_norm + orf_norm, 1e-12)) * np.nan_to_num(state_spread, nan=0.0)

    if representation in ("kernel", "hybrid"):
        feats, reduction = _fast_svd_reduce(feats, n_components)
        prefix = "hpc" if representation == "hybrid" else "kpc"
        names = [f"{prefix}{j}" for j in range(feats.shape[1])]

    table_data = {
        "n_cells": n_eff[keep].astype(int),
        "reliability": rel[keep],
        "state_spread": state_spread,
    }
    if bridging_score is not None:
        table_data["bridging_score"] = bridging_score
    if donor_all is not None:
        table_data["donor"] = donor_all[keep]
    if nctx_all is not None:
        table_data["n_contexts"] = nctx_all[keep].astype(int)
    table = pd.DataFrame(table_data, index=ids)

    vc = model.vc
    get_uns(adata)[PROFILE_KEY] = {
        "features": pd.DataFrame(feats, index=table.index, columns=names),
        "clone_table": table,
        "variance_components": vc.as_dict(),
        "params": {
            **model.params,
            "donor_key": donor_key,
            "min_cells": int(min_cells),
            "n_components": int(n_components),
            "input_sha256": fp,
        },
        "reduction": reduction,
    }
    log(
        f"clone profiles ({representation}): {table.shape[0]} clones (>= {min_cells} cells, {vc.n_cells} cells in all). "
        f"Profiles are shrunk, so a clone reaches reliability 0.5 at {vc.min_cells_for(0.5)} cells; nothing is filtered on that.",
        verbose,
    )
    return table


def get_profiles(adata) -> dict:
    """Stored profile results (raises if :func:`clone_profiles` was not run)."""
    prof = get_uns(adata).get(PROFILE_KEY)
    if prof is None:
        raise ValueError("Run threadfin.tl.clone_profiles() (or threadfin.run()) first.")
    return prof


def _feature_rng_state(adata) -> str:
    """Recover old serialized models by matching their stored features."""
    prof = get_profiles(adata)
    p = prof["params"]
    if p.get("feature_rng_state") is not None:
        return p["feature_rng_state"]
    rep = p.get("representation", "kernel")
    for bandwidth in (p.get("bandwidth", "median"), "median", "local"):
        model = build_model(
            adata, clone_key=p["clone_key"], basis=p["basis"], context_key=p.get("context_key"),
            representation=rep, n_features=p["n_features"], bandwidth=bandwidth,
            smooth=p.get("smooth", 0), hybrid_weight=p.get("hybrid_weight", 0.5),
            random_state=p["random_state"],
        )
        if not np.isclose(model.params["bandwidth"], p.get("bandwidth", model.params["bandwidth"])):
            continue
        blup, _, _ = model.group_blups(model.clone_codes, len(model.clone_index))
        index = pd.Index(model.clone_index.astype(str)).get_indexer(prof["features"].index)
        if np.any(index < 0):
            break
        projected = project_features(adata, blup[index])
        if np.allclose(projected, prof["features"].to_numpy(), rtol=1e-7, atol=1e-9):
            p["feature_rng_state"] = model.params["feature_rng_state"]
            return p["feature_rng_state"]
    raise ValueError("Stored kernel features cannot be reproduced from the current cells and settings. "
                     "Rerun clone_profiles before bootstrap or snapshot analysis.")


def model_from_adata(adata, *, unsmoothed: bool = False, representation: str | None = None) -> ProfileModel:
    """Rebuild the fitted feature map; optionally omit smoothing for statistics."""
    p = get_profiles(adata)["params"]
    if p.get("input_sha256") is not None:
        current = _input_fingerprint(adata, p["basis"], p["clone_key"], p.get("context_key"), p.get("donor_key"))
        if current != p["input_sha256"]:
            raise ValueError("Cells, clone/context labels or embedding changed since clone_profiles; "
                             "refit profiles before downstream analysis.")
    rep = representation or p["representation"]
    state = _feature_rng_state(adata) if rep in ("kernel", "hybrid") and p["representation"] == rep else None
    return build_model(
        adata, clone_key=p["clone_key"], basis=p["basis"], context_key=p.get("context_key"),
        representation=rep, n_features=p["n_features"],
        bandwidth=p.get("bandwidth", "median"), smooth=0 if unsmoothed else p.get("smooth", 0),
        hybrid_weight=p.get("hybrid_weight", 0.5),
        random_state=p["random_state"], feature_rng_state=state,
        _input_sha256=p.get("input_sha256"),
    )


def project_features(adata, blup: np.ndarray) -> np.ndarray:
    """Map raw BLUPs (bootstrap replicates, time snapshots) into profile space."""
    red = get_profiles(adata).get("reduction")
    if red is None:
        return blup
    return (blup - np.asarray(red["raw_mean"])) @ np.asarray(red["components"]).T
