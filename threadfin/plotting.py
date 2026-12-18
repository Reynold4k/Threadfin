"""Figures for Threadfin results (matplotlib; publication style).

Every function accepts an optional ``ax`` (or ``fig``), never calls
``plt.show()`` and returns the figure for further editing. ``save=`` writes
the figure (PDF/SVG keep text editable).

Colour rules used throughout (validated categorical palette, fixed order):

* programmes / categories take slots 1-8 in a fixed order and never cycle;
  a 9th category folds into grey "other";
* scatter plots with more than three categories are drawn as small
  multiples (each category highlighted on grey), because more than three
  hues cannot all be told apart when any two points may touch;
* text is always ink-coloured; colour lives on the marks only.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "set_style",
    "category_colors",
    "clone_map",
    "coherence",
    "programme_composition",
    "stability",
    "association",
    "memory",
    "label_effects",
    "heritability",
    "overview",
    "spatial_clones",
    "spatial_bridges",
    "profile_explanation",
    "trajectory_curve",
    "cells",
    "signature_heatmap",
]

# validated categorical order (adjacent-pair CVD and normal-vision checks pass)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
OTHER = "#c3c2b7"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#1c5cab", "#6da7ec", "#f0efec", "#ec8a7e", "#c03a3a"]


# --------------------------------------------------------------------------- style


def set_style(font_size: float = 7.0) -> None:
    """Nature-style defaults: small sans text, hairline axes, editable PDF text."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": font_size,
        "axes.titlesize": font_size + 1,
        "axes.labelsize": font_size,
        "xtick.labelsize": font_size - 0.5,
        "ytick.labelsize": font_size - 0.5,
        "legend.fontsize": font_size - 0.5,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def category_colors(categories) -> dict:
    """Fixed-order colours for categories; beyond eight, grey 'other'."""
    cats = list(categories)
    return {c: (PALETTE[i] if i < len(PALETTE) else OTHER) for i, c in enumerate(cats)}


def _finish(fig, save):
    if save:
        fig.savefig(save)
    return fig


def _ax(ax, figsize=(3.2, 2.6)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    return ax.get_figure(), ax


def _clone_table(adata):
    prof = adata.uns.get("threadfin", {}).get("profiles")
    return None if prof is None else prof["clone_table"]


# --------------------------------------------------------------------------- clone map


def clone_map(
    adata,
    color: str | None = None,
    *,
    size_range: tuple = (2, 60),
    facet: bool | None = None,
    ncols: int = 4,
    ax=None,
    fig=None,
    title: str | None = None,
    save: str | None = None,
    **legacy_kwargs,
):
    """Scatter of clones (one point per clone; size = number of cells).

    With :func:`threadfin.tl.find_programmes` results, points are placed by
    the UMAP of clone profiles and ``color`` defaults to ``clone_programme``.
    More than three categories are drawn as small multiples (one panel per
    category, highlighted on grey) unless ``facet=False``. Numeric columns use
    a single-hue blue scale.

    Falls back to the v3 layout (``uns['threadfin']['clone_map']`` from
    :func:`threadfin.clonotype_recluster`) when no v4 clone table exists.
    """
    table = _clone_table(adata)
    if table is None or "x" not in table.columns:
        return _legacy_clone_map(adata, color=color or "clone_cluster", ax=ax, title=title, save=save,
                                 **legacy_kwargs)
    return _clone_map_of_table(table, color, size_range=size_range, facet=facet, ncols=ncols, ax=ax, fig=fig,
                               title=title, save=save)


def _clone_map_of_table(table, color=None, *, size_range=(2, 60), facet=None, ncols=4, ax=None, fig=None,
                        title=None, save=None):
    """:func:`clone_map` of a given clone table (``x``, ``y``, ``n_cells`` and the ``color`` column)."""
    color = color or "clone_programme"
    tab = table.dropna(subset=["x", "y"])
    if color not in tab.columns:
        raise KeyError(f"'{color}' is not a column of the clone table.")
    n = tab["n_cells"].astype(float)
    lo, hi = size_range
    s = lo + (hi - lo) * (np.log1p(n) - np.log1p(n.min())) / max(np.log1p(n.max()) - np.log1p(n.min()), 1e-9)
    order = np.argsort(n.to_numpy())[::-1]  # draw big clones first, small on top
    values = tab[color]
    categorical = not pd.api.types.is_numeric_dtype(values) or isinstance(values.dtype, pd.CategoricalDtype)

    if categorical:
        cats = [c for c in pd.Categorical(values.dropna()).categories if (values == c).any()]
        if facet is None:
            facet = len(cats) > 3
        if facet:
            nrow = int(np.ceil(len(cats) / ncols))
            if fig is None:
                fig, axes = plt.subplots(nrow, ncols, figsize=(1.45 * ncols, 1.45 * nrow), squeeze=False)
            else:
                axes = np.array(fig.subplots(nrow, ncols, squeeze=False))
            for k, ax_k in enumerate(axes.ravel()):
                ax_k.set_xticks([]), ax_k.set_yticks([])
                for sp_ in ax_k.spines.values():
                    sp_.set_visible(False)
                if k >= len(cats):
                    continue
                cat = cats[k]
                hit = (values == cat).to_numpy()
                ax_k.scatter(tab["x"].to_numpy()[order], tab["y"].to_numpy()[order], s=s.to_numpy()[order] * 0.5,
                             color=OTHER, alpha=0.35, linewidths=0, rasterized=True)
                idx = order[hit[order]]
                ax_k.scatter(tab["x"].to_numpy()[idx], tab["y"].to_numpy()[idx], s=s.to_numpy()[idx],
                             color=PALETTE[0], edgecolors="white", linewidths=0.3, rasterized=True)
                ax_k.set_title(f"{cat}  (n={int(hit.sum())})", fontsize=mpl.rcParams["font.size"], color=INK, pad=2)
            if title:
                fig.suptitle(title, color=INK)
            return _finish(fig, save)
        fig, ax = _ax(ax)
        colors = category_colors(cats)
        for cat in cats:
            hit = (values == cat).to_numpy()
            idx = order[hit[order]]
            ax.scatter(tab["x"].to_numpy()[idx], tab["y"].to_numpy()[idx], s=s.to_numpy()[idx],
                       color=colors[cat], edgecolors="white", linewidths=0.3, label=str(cat), rasterized=True)
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=1.2, handletextpad=0.3)
    else:
        fig, ax = _ax(ax)
        cmap = mpl.colors.LinearSegmentedColormap.from_list("tf_blue", BLUE_RAMP)
        sc_ = ax.scatter(tab["x"].to_numpy()[order], tab["y"].to_numpy()[order], s=s.to_numpy()[order],
                         c=values.astype(float).to_numpy()[order], cmap=cmap, edgecolors="white",
                         linewidths=0.3, rasterized=True)
        fig.colorbar(sc_, ax=ax, shrink=0.7, label=color)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel("clone profile UMAP 1")
    ax.set_ylabel("clone profile UMAP 2")
    ax.set_title(title or f"{len(tab):,} clones", color=INK)
    return _finish(fig, save)


def _legacy_clone_map(adata, color="clone_cluster", size_by="n_cells", size_range=(20, 400), ax=None,
                      palette=None, title=None, save=None):
    """v3 clone map (one point per clonotype from clonotype_recluster)."""
    cm = adata.uns.get("threadfin", {}).get("clone_map")
    if cm is None:
        raise ValueError("Run threadfin.run() / threadfin.tl.find_programmes() (or the v3 "
                         "clonotype_recluster) first.")
    if "x" not in cm.columns:
        raise ValueError("Clone map has no embedding; run clonotype_recluster(embed_clones=True).")
    fig, ax = _ax(ax, figsize=(7, 6))
    sizes = cm[size_by].astype(float)
    lo, hi = size_range
    s = ((sizes - sizes.min()) / (sizes.max() - sizes.min()) * (hi - lo) + lo
         if sizes.max() > sizes.min() else np.full(len(sizes), (lo + hi) / 2))
    values = cm[color]
    if isinstance(values.dtype, pd.CategoricalDtype) or values.dtype == object:
        cats = pd.Categorical(values)
        palette = palette or category_colors(cats.categories)
        for cat in cats.categories:
            m = np.asarray(cats == cat)
            ax.scatter(cm["x"][m], cm["y"][m], s=s[m], color=palette.get(cat, OTHER), label=str(cat),
                       alpha=0.85, edgecolors="white", linewidths=0.3)
        ax.legend(title=color, loc="center left", bbox_to_anchor=(1.0, 0.5))
    else:
        sc_ = ax.scatter(cm["x"], cm["y"], s=s, c=values.astype(float), cmap="viridis", alpha=0.85,
                         edgecolors="white", linewidths=0.3)
        plt.colorbar(sc_, ax=ax, label=color)
    ax.set_xlabel("Clone UMAP 1")
    ax.set_ylabel("Clone UMAP 2")
    ax.set_title(title or f"Clonotype map (n={len(cm)} clones, colored by {color})")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300, bbox_inches="tight")
    return fig, ax


# --------------------------------------------------------------------------- statistics panels


def coherence(adata, *, result: dict | None = None, ax=None, save=None):
    """Observed clonal ICC next to the within-stratum permutation null.

    Two bars: the share of variance explained by clone identity, and the same
    statistic after shuffling clone labels within strata (whisker = 95% of
    permutations). The excess of the first over the second is the clonal
    signal beyond sampling.

    ``result`` is a :func:`threadfin.tl.clonal_coherence` result to draw; by default the most recent one
    stored in ``adata.uns``.
    """
    res = result if result is not None else adata.uns.get("threadfin", {}).get("coherence")
    if res is None:
        raise ValueError("Run threadfin.tl.clonal_coherence() first.")
    fig, ax = _ax(ax, figsize=(2.2, 2.2))
    null = np.asarray(res["null"]) * 100
    obs = res["icc"] * 100
    lo, hi = np.quantile(null, [0.025, 0.975])
    ax.bar([0, 1], [obs, null.mean()], width=0.6, color=[PALETTE[0], OTHER])
    ax.errorbar([1], [null.mean()], yerr=[[null.mean() - lo], [hi - null.mean()]], fmt="none",
                ecolor=INK_2, elinewidth=0.8, capsize=2)
    top = max(obs, hi)
    for x, v in ((0, obs), (1, null.mean())):
        ax.text(x, (hi if x == 1 else v) + 0.03 * top, f"{v:.1f}%", ha="center", va="bottom", color=INK)
    strata = res.get("strata_key")
    ax.set_xticks([0, 1], ["observed", f"shuffled\nwithin {strata}" if strata else "shuffled"])
    ax.set_ylim(0, top * 1.25)
    ax.set_ylabel("variance explained by clone (%)")
    ax.set_title(f"clonal coherence (p = {res['p_value']:.2g})", color=INK)
    return _finish(fig, save)


def programme_composition(adata, state_key: str, *, programme_key: str = "clone_programme",
                          weight: str = "cells", ax=None, save=None, legend: bool = True):
    """Stacked bars: share of each cell state in each programme.

    ``weight="cells"`` (default) shows the fraction of the programme's cells; ``weight="clones"`` counts every
    clone once (see :func:`threadfin.tl.programme_composition`).
    """
    from .programmes import programme_composition as _composition

    frac = _composition(adata, state_key, key=programme_key, weight=weight)
    return _composition_bars(frac, weight=weight, ax=ax, save=save, legend=legend)


def _composition_bars(frac, *, weight="cells", ax=None, save=None, legend=True):
    """:func:`programme_composition` of a given composition table (programmes x states)."""
    frac = frac.copy()
    states = list(frac.sum(axis=0).sort_values(ascending=False).index)
    if len(states) > 8:  # fold the tail into "other"
        frac["other"] = frac[states[7:]].sum(axis=1)
        states = states[:7] + ["other"]
    frac = frac[states]
    colors = category_colors(states)
    if "other" in colors:
        colors["other"] = OTHER
    fig, ax = _ax(ax, figsize=(3.0, 0.25 * len(frac) + 0.8))
    left = np.zeros(len(frac))
    ypos = np.arange(len(frac))[::-1]
    for st in states:
        vals = frac[st].to_numpy()
        ax.barh(ypos, vals, left=left, height=0.7, color=colors[st], edgecolor="white", linewidth=0.8, label=str(st))
        left += vals
    ax.set_yticks(ypos, [str(i) for i in frac.index])
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of programme cells" if weight == "cells" else "mean fraction per clone")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=0.8, handletextpad=0.4)
    return _finish(fig, save)


def stability(adata, *, ax=None, save=None):
    """Bootstrap stability (Jaccard) of each programme, with the 0.75 / 0.6 guides."""
    prog = adata.uns.get("threadfin", {}).get("programmes")
    if prog is None:
        raise ValueError("Run threadfin.tl.find_programmes() first.")
    return _stability_bars(prog["summary"], prog["params"]["stability_threshold"], ax=ax, save=save)


def _stability_bars(summ, threshold, *, ax=None, save=None):
    """:func:`stability` of a given programme table (``stability`` column) and stability threshold."""
    fig, ax = _ax(ax, figsize=(2.6, 2.0))
    x = np.arange(len(summ))
    ax.bar(x, summ["stability"], width=0.6, color=PALETTE[0])
    for thr, lab in ((threshold, "stable"), (0.6, "do not interpret below")):
        ax.axhline(thr, color=MUTED, linewidth=0.6)
        ax.text(1.02, thr, lab, transform=ax.get_yaxis_transform(), color=INK_2, va="center", ha="left",
                fontsize=mpl.rcParams["font.size"] - 1, clip_on=False)
    ax.set_xticks(x, [str(i) for i in summ.index])
    ax.set_xlim(-0.6, len(summ) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("bootstrap Jaccard")
    ax.set_title("programme stability", color=INK)
    return _finish(fig, save)


def association(table: pd.DataFrame, *, level=None, ax=None, save=None, title: str | None = None):
    """Forest plot of clone-level programme effects from :func:`threadfin.tl.association_test`.

    Categorical labels: Mantel-Haenszel odds ratios with 95% CIs (log scale)
    for one ``level``; numeric labels: rank effects. Filled markers mark
    FDR < 0.05.
    """
    tab = table.copy()
    fig, ax = _ax(ax, figsize=(2.8, 0.22 * tab["programme"].nunique() + 0.9))
    if "level" in tab.columns:
        level = level if level is not None else tab.groupby("level")["n_clones_level"].first().idxmin()
        tab = tab[tab["level"].astype(str) == str(level)]
        y = np.arange(len(tab))[::-1]
        est = tab["odds_ratio"].to_numpy(dtype=float)
        lo = tab["ci_low"].to_numpy(dtype=float)
        hi = tab["ci_high"].to_numpy(dtype=float)
        ok = np.isfinite(est) & (est > 0)
        ax.hlines(y[ok], np.where(np.isfinite(lo[ok]), lo[ok], est[ok]),
                  np.where(np.isfinite(hi[ok]), hi[ok], est[ok]), color=INK_2, linewidth=0.8)
        sig = (tab["fdr"] < 0.05).to_numpy()
        ax.scatter(est[ok & sig], y[ok & sig], color=PALETTE[0], s=18, zorder=3, edgecolors="white", linewidths=0.5)
        ax.scatter(est[ok & ~sig], y[ok & ~sig], facecolor="white", edgecolor=PALETTE[0], s=18, zorder=3,
                   linewidths=0.8)
        ax.set_xscale("log")
        ax.axvline(1.0, color=MUTED, linewidth=0.6)
        ax.set_xlabel(f"odds ratio (clones), '{level}'")
    else:
        y = np.arange(len(tab))[::-1]
        eff = tab["rank_effect"].to_numpy(dtype=float)
        sig = (tab["fdr"] < 0.05).to_numpy()
        ax.scatter(eff[sig], y[sig], color=PALETTE[0], s=18, zorder=3)
        ax.scatter(eff[~sig], y[~sig], facecolor="white", edgecolor=PALETTE[0], s=18, zorder=3, linewidths=0.8)
        ax.axvline(0.0, color=MUTED, linewidth=0.6)
        ax.set_xlabel("rank effect (programme vs other clones)")
    ax.set_yticks(y, tab["programme"].astype(str))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title or (str(tab["label"].iloc[0]) if len(tab) else ""), color=INK)
    return _finish(fig, save)


def memory(res: dict, *, ax=None, save=None):
    """Clonal memory: how much a clone changes between snapshots, vs other clones.

    Bars show the mean noise-corrected squared change of the same clone and of
    other same-donor clones seen at the same levels; the title gives the memory
    index with its 95% CI. A noise-corrected change can be negative.
    """
    fig, ax = _ax(ax, figsize=(2.2, 2.0))
    vals = [res["mean_change"], res["mean_change_random"]]
    ax.bar([0, 1], vals, width=0.6, color=[PALETTE[0], OTHER])
    other = "other\nclone" if res.get("reference", "persistent") == "persistent" else "random\nclone"
    ax.set_xticks([0, 1], ["same\nclone", other])
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_ylabel("state change between snapshots")
    ax.set_ylim(min(0.0, min(vals) * 1.25), max(vals) * 1.25 if max(vals) > 0 else 1)
    lo, hi = res["memory_index_ci"]
    ax.set_title(f"memory index {res['memory_index']:.2f} [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) and np.isfinite(hi)
                 else f"memory index {res['memory_index']:.2f} (no interval; not interpretable)", color=INK)
    return _finish(fig, save)


def label_effects(results: dict, *, ax=None, save=None):
    """How much of the difference between clones each label explains.

    ``results`` maps label names to :func:`threadfin.tl.profile_association`
    results. Blue: share of clone-profile variance explained by the label;
    grey: the same with labels shuffled among clones of the same donor.
    """
    labels = list(results)
    if not labels:
        raise ValueError("No label results to plot.")
    fig, ax = _ax(ax, figsize=(3.4, 0.42 * len(labels) + 0.9))
    y = np.arange(len(labels))[::-1].astype(float)
    obs = np.array([100 * results[k]["r2"] for k in labels])
    null = np.array([100 * results[k]["null_mean"] for k in labels])
    ax.barh(y + 0.18, obs, height=0.34, color=PALETTE[0], label="observed")
    ax.barh(y - 0.18, null, height=0.34, color=OTHER, label="labels shuffled among clones")
    for yy, v, k in zip(y, obs, labels):
        ax.text(v, yy + 0.18, f"  p = {results[k]['p_value']:.2g}", va="center", color=INK,
                fontsize=mpl.rcParams["font.size"] - 1)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(obs.max(), null.max()) * 1.35)
    ax.set_xlabel("difference between clones explained (%)")
    ax.legend(loc="lower right", frameon=False, fontsize=mpl.rcParams["font.size"] - 1)
    return _finish(fig, save)


def heritability(table: pd.DataFrame, *, highlight: dict | None = None, n_label: int = 12,
                 ax=None, save=None):
    """Genes ranked by clonal ICC; optional gene sets highlighted (<= 3 sets)."""
    fig, ax = _ax(ax, figsize=(3.0, 2.2))
    tab = table.sort_values("icc", ascending=False)
    rank = np.arange(1, len(tab) + 1)
    ax.scatter(rank, tab["icc"], s=3, color=OTHER, linewidths=0, rasterized=True)
    if highlight:
        for (name, genes), col in zip(highlight.items(), PALETTE[:3]):
            m = tab.index.isin(genes)
            ax.scatter(rank[m], tab["icc"][m], s=12, color=col, edgecolors="white", linewidths=0.3, label=name)
        ax.legend(loc="upper right", handletextpad=0.3)
    for i, (gene, row) in enumerate(tab.head(n_label).iterrows()):
        ax.text(rank[i] * 1.15, row["icc"], gene, fontsize=mpl.rcParams["font.size"] - 1.5, color=INK_2,
                va="center", fontstyle="italic")
    ax.set_xscale("log")
    ax.set_xlabel("gene rank")
    ax.set_ylabel("clonal ICC")
    return _finish(fig, save)


def overview(adata, *, state_key: str | None = None, coherence_result: dict | None = None,
             composition_weight: str = "cells", save=None, result=None):
    """Four-panel summary of a :func:`threadfin.run` result.

    ``coherence_result`` is the coherence result to show in panel b (``result.plot()`` passes
    ``result.coherence``); by default the most recent :func:`threadfin.tl.clonal_coherence` stored in
    ``adata.uns``. ``composition_weight`` is passed to :func:`programme_composition` for panel d.
    ``result`` (a :class:`threadfin.ThreadfinResult`; ``result.plot()`` passes itself) draws that run's own clone
    map, programmes, stabilities and composition, also after later :mod:`threadfin.tl` calls changed those stored in
    ``adata``; without it, the figure shows what ``adata`` holds now.
    """
    set_style()
    fig = plt.figure(figsize=(7.2, 5.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], hspace=0.55, wspace=0.6)
    sub = fig.add_subfigure(gs[:, 0])
    if result is not None:
        table = result.clones
        summ = result.programmes if len(result.programmes) else None
        threshold = (result._uns().get("programmes", {}).get("params", {}).get("stability_threshold")
                     if summ is not None else None)
        composition = result.composition
        coherence_result = result.coherence if coherence_result is None else coherence_result
    else:
        table = _clone_table(adata)
        prog = adata.uns.get("threadfin", {}).get("programmes", {})
        summ = prog.get("summary")
        threshold = prog.get("params", {}).get("stability_threshold") if summ is not None else None
        composition = None
    has_programmes = summ is not None and len(summ) > 0 and table is not None and "clone_programme" in table
    if has_programmes:
        _clone_map_of_table(table, fig=sub, ncols=2, facet=True)
        sub.suptitle("a  clonal programmes on the clone map", x=0.02, ha="left", color=INK, fontweight="bold")
    elif table is not None and "x" in table.columns:
        # no programmes (too few reliably profiled clones): the map itself, coloured by clone size
        _clone_map_of_table(table, "n_cells", ax=sub.add_subplot(1, 1, 1))
        sub.suptitle("a  clone map (no programmes)", x=0.02, ha="left", color=INK, fontweight="bold")
    ax_b = fig.add_subplot(gs[0, 1])
    coherence(adata, result=coherence_result, ax=ax_b)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 1:])
    if not has_programmes:
        for ax in (ax_c, ax_d):
            ax.axis("off")
            ax.text(0.5, 0.5, "no clonal programmes:\ntoo few reliably profiled clones", ha="center",
                    va="center", color=INK_2, transform=ax.transAxes)
    else:
        _stability_bars(summ, threshold, ax=ax_c)
        if state_key is not None:
            if composition is not None:
                _composition_bars(composition, weight=composition_weight, ax=ax_d)
            else:
                programme_composition(adata, state_key, weight=composition_weight, ax=ax_d)
            ax_d.set_title("programme composition by cell state"
                           + (" (clones weighted equally)" if composition_weight == "clones" else ""), color=INK)
        else:
            ax_d.bar(range(len(summ)), summ["n_clones"], width=0.6, color=PALETTE[0])
            ax_d.set_xticks(range(len(summ)), [str(i) for i in summ.index])
            ax_d.set_ylabel("clones")
            ax_d.set_title("programme sizes", color=INK)
    for ax, lab, dx in ((ax_b, "b", -0.28), (ax_c, "c", -0.28), (ax_d, "d", -0.12)):
        ax.text(dx, 1.12, lab, transform=ax.transAxes, fontweight="bold", color=INK,
                fontsize=mpl.rcParams["font.size"] + 2)
    return _finish(fig, save)


# --------------------------------------------------------------------------- cell-level panels (v3)


def cells(adata, color: str = "clone_cluster", basis: str = "X_umap", ax=None, palette: dict | None = None,
          s: float = 10, title: str | None = None, save: str | None = None):
    """Cells on an embedding coloured by an ``obs`` column (cells without a value in grey)."""
    if basis not in adata.obsm:
        raise KeyError(f"{basis!r} not in adata.obsm.")
    if color not in adata.obs.columns:
        raise KeyError(f"{color!r} not in adata.obs.")
    fig, ax = _ax(ax, figsize=(7, 6))
    xy = np.asarray(adata.obsm[basis])
    values = adata.obs[color]
    if isinstance(values.dtype, pd.CategoricalDtype) or values.dtype == object:
        cats = pd.Categorical(values)
        palette = palette or category_colors(cats.categories)
        na = values.isna().to_numpy()
        if na.any():
            ax.scatter(xy[na, 0], xy[na, 1], s=s, color="lightgrey", alpha=0.3, label="no BCR", rasterized=True)
        for cat in cats.categories:
            m = np.asarray(cats == cat) & ~na
            ax.scatter(xy[m, 0], xy[m, 1], s=s, color=palette.get(cat, OTHER), label=str(cat), alpha=0.8,
                       rasterized=True)
        ax.legend(title=color, loc="center left", bbox_to_anchor=(1.0, 0.5), markerscale=2)
    else:
        cmap = mpl.colors.LinearSegmentedColormap.from_list("tf_blue", BLUE_RAMP)
        sc_ = ax.scatter(xy[:, 0], xy[:, 1], s=s, c=pd.to_numeric(values, errors="coerce"), cmap=cmap,
                         alpha=0.8, rasterized=True)
        plt.colorbar(sc_, ax=ax, label=color)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title or f"Cells colored by {color}")
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300, bbox_inches="tight")
    return fig, ax


def signature_heatmap(adata, signatures: dict, groupby: str = "clone_cluster", layer: str | None = None,
                      z_score: bool = True, ax=None, cmap: str = "viridis", save: str | None = None):
    """Mean expression of gene signatures per group (z-scored across groups).

    Only the signature genes are densified, so this is safe on large datasets.
    """
    obs_groups = adata.obs[groupby]
    groups = list(pd.Categorical(obs_groups.dropna()).categories)
    genes = sorted({g for gs_ in signatures.values() for g in gs_ if g in adata.var_names})
    x = adata[:, genes].layers[layer] if layer else adata[:, genes].X
    if hasattr(x, "toarray"):
        x = x.toarray()
    expr = pd.DataFrame(np.asarray(x), index=adata.obs_names, columns=genes)
    mat = pd.DataFrame(index=groups, columns=list(signatures), dtype=float)
    for g in groups:
        idx = (obs_groups == g).to_numpy()
        if idx.sum() == 0:
            continue
        sub = expr.iloc[idx]
        for sig, gs_ in signatures.items():
            present = [ge for ge in gs_ if ge in expr.columns]
            if present:
                mat.loc[g, sig] = float(sub[present].to_numpy().mean())
    mat = mat.dropna(how="all")
    if z_score:
        mat = (mat - mat.mean()) / mat.std(ddof=0)
    fig, ax = _ax(ax, figsize=(max(4, 0.9 * mat.shape[1]), max(3, 0.6 * mat.shape[0])))
    im = ax.imshow(mat.to_numpy(dtype=float), aspect="auto", cmap=cmap)
    ax.set_xticks(range(mat.shape[1]), mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0]), mat.index)
    vals = mat.to_numpy(dtype=float)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(vals[i, j]):
                ax.text(j, i, f"{vals[i, j]:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(vals[i, j]) > np.nanstd(vals) else "black")
    plt.colorbar(im, ax=ax, label="z-scored mean expression" if z_score else "mean expression")
    ax.set_xlabel("Gene signature")
    ax.set_ylabel(groupby)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=300, bbox_inches="tight")
    return fig, ax, mat


# --------------------------------------------------------------------------- v1.0 spatial, interpretability & trajectory


def _resolve_spatial_xy(adata, coord_keys=("x_um", "y_um"), obsm_spatial_key=None) -> np.ndarray:
    if obsm_spatial_key is not None and obsm_spatial_key in adata.obsm:
        return np.asarray(adata.obsm[obsm_spatial_key], dtype=float)[:, :2]
    if coord_keys[0] in adata.obs.columns and coord_keys[1] in adata.obs.columns:
        return adata.obs[[coord_keys[0], coord_keys[1]]].to_numpy(dtype=float)
    if "spatial" in adata.obsm:
        return np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
    raise KeyError(f"Spatial coordinates not found in adata.obs{list(coord_keys)} or adata.obsm['spatial'].")


def spatial_clones(
    adata,
    color: str | None = None,
    *,
    coord_keys: tuple[str, str] = ("x_um", "y_um"),
    obsm_spatial_key: str | None = None,
    section_key: str | None = None,
    section: str | None = None,
    clone_key: str | None = None,
    spot_size: float = 14.0,
    invert_y: bool = True,
    palette: dict | None = None,
    cmap: str = "coolwarm",
    ax=None,
    save: str | None = None,
):
    """Plot spatial V(D)J tissue spots coloured by a clone-level or spot-level variable.

    When ``color`` is omitted, colours spots by their profiled clone's primary
    Threadfin axis (profile PC1), leaving spots without a profiled clone in
    muted grey background.
    """
    from .profiles import get_profiles

    set_style()
    xy = _resolve_spatial_xy(adata, coord_keys=coord_keys, obsm_spatial_key=obsm_spatial_key)
    mask = np.isfinite(xy).all(axis=1)
    if section_key is not None and section_key in adata.obs.columns:
        sec_vals = adata.obs[section_key].astype(str).to_numpy()
        sec_pick = str(section) if section is not None else str(pd.unique(sec_vals)[0])
        mask &= sec_vals == sec_pick

    xy_s = xy[mask]
    obs_s = adata.obs.iloc[np.flatnonzero(mask)]
    prof = adata.uns.get("threadfin", {}).get("profiles")
    ckey = clone_key or (prof["params"]["clone_key"] if prof is not None else "clone_id")

    vals = None
    label_txt = color or "Profile PC1"
    if color is None:
        prof = get_profiles(adata)
        F = prof["features"].to_numpy(dtype=float)
        u, s, _ = np.linalg.svd(F - F.mean(axis=0), full_matrices=False)
        pc1 = pd.Series(u[:, 0] * s[0], index=prof["features"].index.astype(str))
        vals = obs_s[ckey].astype(str).map(pc1)
    elif color in obs_s.columns:
        vals = obs_s[color]
    elif prof is not None and color in prof["clone_table"].columns:
        cmap_ser = prof["clone_table"][color].copy()
        cmap_ser.index = cmap_ser.index.astype(str)
        vals = obs_s[ckey].astype(str).map(cmap_ser)
    else:
        raise KeyError(f"color={color!r} not found in adata.obs or clone_table.")

    fig, ax = _ax(ax, figsize=(4.2, 4.0))
    na = pd.isna(vals).to_numpy()
    if na.any():
        ax.scatter(xy_s[na, 0], xy_s[na, 1], s=spot_size * 0.7, color=GRID, alpha=0.55,
                   linewidths=0, rasterized=True)
    ok = ~na
    if ok.any():
        v_ok = vals.iloc[np.flatnonzero(ok)]
        is_num = pd.api.types.is_numeric_dtype(v_ok) and not pd.api.types.is_bool_dtype(v_ok)
        if is_num:
            num = pd.to_numeric(v_ok, errors="coerce").to_numpy(dtype=float)
            lo, hi = np.nanpercentile(num, [2, 98]) if np.isfinite(num).sum() >= 5 else (np.nanmin(num), np.nanmax(num))
            if not np.isfinite(lo) or lo >= hi:
                lo, hi = np.nanmin(num), np.nanmax(num) + 1e-6
            sc_ = ax.scatter(xy_s[ok, 0], xy_s[ok, 1], c=num, s=spot_size, cmap=cmap,
                             vmin=lo, vmax=hi, linewidths=0, alpha=0.9, rasterized=True)
            cb = fig.colorbar(sc_, ax=ax, shrink=0.72, pad=0.02)
            cb.set_label(label_txt)
        else:
            cats = pd.Categorical(v_ok.astype(str))
            pal = palette or category_colors(cats.categories)
            for cat in cats.categories:
                cm = np.asarray(cats == cat)
                ax.scatter(xy_s[ok][cm, 0], xy_s[ok][cm, 1], s=spot_size, color=pal.get(cat, OTHER),
                           label=str(cat), linewidths=0, alpha=0.88, rasterized=True)
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), markerscale=1.4)
    ax.set_aspect("equal")
    if invert_y:
        ax.invert_yaxis()
    ax.set_xlabel(coord_keys[0])
    ax.set_ylabel(coord_keys[1])
    return _finish(fig, save)


def spatial_bridges(
    adata,
    bridge_table: pd.DataFrame,
    *,
    coord_keys: tuple[str, str] = ("x_um", "y_um"),
    obsm_spatial_key: str | None = None,
    section_key: str | None = None,
    section: str | None = None,
    clone_key: str | None = None,
    top_n: int = 5,
    spot_size: float = 18.0,
    invert_y: bool = True,
    ax=None,
    save: str | None = None,
):
    """Highlight top multi-compartment bridging clones in physical tissue coordinates."""
    set_style()
    xy = _resolve_spatial_xy(adata, coord_keys=coord_keys, obsm_spatial_key=obsm_spatial_key)
    mask = np.isfinite(xy).all(axis=1)
    if section_key is not None and section_key in adata.obs.columns:
        sec_vals = adata.obs[section_key].astype(str).to_numpy()
        sec_pick = str(section) if section is not None else str(pd.unique(sec_vals)[0])
        mask &= sec_vals == sec_pick

    xy_s = xy[mask]
    obs_s = adata.obs.iloc[np.flatnonzero(mask)]
    prof = adata.uns.get("threadfin", {}).get("profiles", {})
    ckey = clone_key or prof.get("params", {}).get("clone_key", "clone_id")

    bridging = bridge_table[bridge_table["is_bridging"].astype(bool)] if "is_bridging" in bridge_table else bridge_table
    chosen = [str(c) for c in bridging.index[: int(top_n)]]
    pal = category_colors(chosen)

    fig, ax = _ax(ax, figsize=(4.4, 4.0))
    ax.scatter(xy_s[:, 0], xy_s[:, 1], s=spot_size * 0.55, color=GRID, alpha=0.5, linewidths=0, rasterized=True)
    cl_s = obs_s[ckey].astype(str).to_numpy()
    for cid in chosen:
        cm = cl_s == cid
        if not cm.any():
            continue
        pts = xy_s[cm]
        col = pal[cid]
        if len(pts) >= 2:
            # Draw minimum-span visual links from clone centroid to its tissue spots
            cent = pts.mean(axis=0)
            for p in pts:
                ax.plot([cent[0], p[0]], [cent[1], p[1]], color=col, alpha=0.35, lw=0.7)
        ax.scatter(pts[:, 0], pts[:, 1], s=spot_size, color=col, edgecolor="white", linewidths=0.35,
                   label=f"{cid} (n={int(cm.sum())})", zorder=4)
    ax.set_aspect("equal")
    if invert_y:
        ax.invert_yaxis()
    ax.set_xlabel(coord_keys[0])
    ax.set_ylabel(coord_keys[1])
    if chosen:
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    return _finish(fig, save)


def profile_explanation(
    explanation: dict,
    *,
    axis: str = "PC1",
    top_n: int = 8,
    ax=None,
    save: str | None = None,
):
    """Diverging bar chart of top positively and negatively driving genes for a clone profile axis."""
    set_style()
    tg = explanation.get("top_genes")
    if tg is None or tg.empty:
        raise ValueError("explanation['top_genes'] is empty; pass log-normalised gene expression to explain_profiles().")
    sub = tg[tg["axis"] == axis]
    if sub.empty:
        raise KeyError(f"axis={axis!r} not found in explanation['top_genes'].")
    pos = sub[sub["direction"] == "positive"].head(int(top_n))
    neg = sub[sub["direction"] == "negative"].head(int(top_n))
    df = pd.concat([neg.iloc[::-1], pos.iloc[::-1]], ignore_index=True)

    fig, ax = _ax(ax, figsize=(4.2, max(2.8, 0.24 * len(df))))
    colors = [PALETTE[1] if v > 0 else PALETTE[0] for v in df["spearman_rho"]]
    y = np.arange(len(df))
    ax.barh(y, df["spearman_rho"].to_numpy(dtype=float), color=colors, height=0.72)
    ax.axvline(0.0, color=INK_2, lw=0.7)
    ax.set_yticks(y, df["gene"].tolist())
    ax.set_xlabel(f"Clone-level Spearman rho ({axis})")
    return _finish(fig, save)


def trajectory_curve(
    dynamics: dict,
    target: str | None = None,
    *,
    palette: dict | None = None,
    ax=None,
    save: str | None = None,
):
    """Plot binned biological dynamics (mean +/- 95% bootstrap CI) along clone geodesic pseudotime."""
    set_style()
    curves = dynamics.get("curves")
    if curves is None or curves.empty:
        raise ValueError("dynamics['curves'] is empty.")
    t_pick = str(target) if target is not None else str(curves["target"].iloc[0])
    sub = curves[curves["target"].astype(str) == t_pick]
    if sub.empty:
        raise KeyError(f"target={t_pick!r} not found in dynamics['curves'].")

    branches = list(pd.unique(sub["branch"]))
    pal = palette or category_colors(branches)
    fig, ax = _ax(ax, figsize=(4.2, 3.0))
    for b in branches:
        sb = sub[sub["branch"] == b].sort_values("pt_mid")
        col = pal.get(b, PALETTE[0])
        x = sb["pt_mid"].to_numpy(dtype=float)
        y = sb["mean"].to_numpy(dtype=float)
        lo = sb["ci_low"].to_numpy(dtype=float)
        hi = sb["ci_high"].to_numpy(dtype=float)
        ax.fill_between(x, lo, hi, color=col, alpha=0.2, linewidth=0)
        ax.plot(x, y, "-o", color=col, markersize=3.2, label=str(b))
    ax.set_xlabel("Clone geodesic pseudotime")
    ax.set_ylabel(t_pick)
    if len(branches) > 1:
        ax.legend(loc="best")
    return _finish(fig, save)
