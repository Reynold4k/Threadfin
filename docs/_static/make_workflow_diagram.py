#!/usr/bin/env python3
"""
Generate a Nature Methods-style modular visual workflow architecture diagram for the
Threadfin v1.0.0 GitHub README (`docs/_static/threadfin_workflow.png` + `.svg`).

Visual modular flow (left -> right across 5 crisp numbered modules with embedded micro-diagrams,
zero walls of bullet text, zero overall title, zero bottom footnote):
  Module 1: Multi-Modal Inputs (scRNA + BCR/TCR/barcodes & Spatial GEX+V(D)J H&E spots)
  Module 2: Receptor-Blind & Context Centring (IG/TCR masked, B-intrinsic renorm, z_i = x_i - mu_s)
  Module 3: Hybrid Kernel & Adaptive BLUP (multi-scale ORF + exact mean Fréchet means + 2-way BLUP)
  Module 4: Clone Space & Calibrated Inference (Clone UMAP / FeatureMAP-GVA, ICC null, programmes)
  Module 5: Open-Box Attribution & Spatial Discovery (explain_profiles, trajectories, H&E + 0-spot + 3D)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT_DIR = Path(__file__).resolve().parent

W_MM, H_MM = 220.0, 92.0
MM_TO_IN = 1.0 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
    "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
})

NAVY = "#16324f"
ROYAL = "#1f6feb"
SLATE = "#4b647d"
TEAL = "#17897e"
AMBER = "#d97706"
ORANGE = "#e06a2b"
CRIMSON = "#c93b50"
PURPLE = "#6f42c1"
INK = "#1a202c"
MUTED = "#5a6675"
WHITE = "#ffffff"


def rbox(ax, x, y, w, h, fc=WHITE, ec="#cfd8e3", lw=0.8, r=2.2, zorder=1, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=zorder)
    ax.add_patch(p)
    return p


def mod_header(ax, x, y, w, num: str, title: str, col: str, bg_tint: str, api: str):
    # Outer modular card
    rbox(ax, x, y, w, 84.0, fc=bg_tint, ec=col, lw=0.95, r=2.6, zorder=1, alpha=0.95)
    # Crisp top accent bar
    rbox(ax, x, y + 74.5, w, 9.5, fc=col, ec=col, lw=0.4, r=2.4, zorder=2)
    ax.add_patch(Rectangle((x, y + 74.5), w, 3.2, facecolor=col, edgecolor="none", zorder=2.1))
    # White circular step badge + title
    ax.add_patch(Circle((x + 4.4, y + 79.3), 2.55, facecolor=WHITE, edgecolor="none", zorder=3))
    ax.text(x + 4.4, y + 79.2, num, ha="center", va="center", fontsize=6.6, fontweight="bold", color=col, zorder=4)
    ax.text(x + 8.3, y + 79.3, title, ha="left", va="center", fontsize=6.5, fontweight="bold", color=WHITE, zorder=4)
    # Inner crisp white visual canvas
    rbox(ax, x + 2.0, y + 10.2, w - 4.0, 62.3, fc=WHITE, ec="#dde5ef", lw=0.6, r=1.8, zorder=1.5)
    # Bottom monospace API ribbon
    rbox(ax, x + 2.0, y + 2.2, w - 4.0, 6.4, fc=WHITE, ec=col, lw=0.55, r=1.3, zorder=2, alpha=0.92)
    ax.text(x + w / 2, y + 5.4, api, ha="center", va="center",
            fontsize=5.0, family="monospace", fontweight="bold", color=col, zorder=3)


def arrow(ax, p0, p1, color=NAVY, lw=1.25, ms=9.5):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=0.48,head_width=0.28",
                                 color=color, linewidth=lw, mutation_scale=ms, zorder=6))


def main() -> None:
    rng = np.random.default_rng(19)
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, H_MM * MM_TO_IN), dpi=300, facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W_MM)
    ax.set_ylim(0, H_MM)
    ax.axis("off")

    # 5 equal-rhythm modular columns across 220 mm:
    # x starts: 3.0, 46.8, 90.6, 134.4, 178.2 | w = 38.8 mm | gap = 5.0 mm (total 3+5*38.8+4*5 = 217 mm)
    MW = 38.8
    GAP = 5.0
    XS = [3.0 + i * (MW + GAP) for i in range(5)]
    Y0 = 4.0

    # =========================================================================
    # MODULE 1: Multi-Modal Inputs
    # =========================================================================
    mod_header(ax, XS[0], Y0, MW, "1", "Inputs", NAVY, "#f2f6fa",
               "read_contigs · assign_dominant")
    x1 = XS[0]

    # Top mini-diagram: Single-cell RNA + VDJ/barcodes
    rbox(ax, x1 + 3.4, Y0 + 42.5, MW - 6.8, 28.2, fc="#f8fbff", ec="#d0dfef", lw=0.55, r=1.4, zorder=2)
    ax.text(x1 + MW / 2, Y0 + 69.2, "Single-cell RNA + V(D)J", ha="center", va="top",
            fontsize=5.4, fontweight="bold", color=NAVY, zorder=3)
    for (mx, my, col, npt) in [(x1 + 10.5, Y0 + 57.5, ROYAL, 24), (x1 + 16.2, Y0 + 58.6, AMBER, 20), (x1 + 14.5, Y0 + 52.8, CRIMSON, 22)]:
        p = rng.normal([mx, my], [2.1, 1.6], (npt, 2))
        ax.scatter(p[:, 0], p[:, 1], s=4.0, color=col, alpha=0.82, linewidths=0, zorder=3)
    # Mini receptor lineage trees on right
    for tx, tcol in [(x1 + 25.0, PURPLE), (x1 + 31.8, TEAL)]:
        ax.plot([tx, tx], [Y0 + 50.8, Y0 + 53.4], color=tcol, lw=0.85, zorder=3)
        ax.plot([tx, tx - 2.3], [Y0 + 53.4, Y0 + 56.8], color=tcol, lw=0.75, zorder=3)
        ax.plot([tx, tx + 2.3], [Y0 + 53.4, Y0 + 56.8], color=tcol, lw=0.75, zorder=3)
        ax.scatter([tx - 2.3, tx + 2.3], [Y0 + 56.8, Y0 + 56.8], s=7.0, color=tcol, zorder=4)
    ax.text(x1 + MW / 2, Y0 + 44.0, "scBCR · scTCR · lineage barcodes", ha="center", va="bottom",
            fontsize=4.6, color=MUTED, zorder=3)

    # Bottom mini-diagram: Spatial GEX + V(D)J tissue
    rbox(ax, x1 + 3.4, Y0 + 12.2, MW - 6.8, 28.2, fc="#fdf4f6", ec="#e8c3cd", lw=0.55, r=1.4, zorder=2)
    ax.text(x1 + MW / 2, Y0 + 39.0, "Spatial GEX + V(D)J", ha="center", va="top",
            fontsize=5.4, fontweight="bold", color=NAVY, zorder=3)
    # Mini vector H&E lymphoid tissue with follicles & capture spots
    cx_h, cy_h, rx_h, ry_h = x1 + 13.5, Y0 + 26.2, 7.2, 6.2
    ang = np.linspace(0, 2 * np.pi, 60)
    rad = 1.0 + 0.08 * np.sin(3 * ang + 0.5)
    ax.add_patch(Polygon(np.column_stack([cx_h - 1.0 + rx_h * rad * np.cos(ang), cy_h - 0.9 + ry_h * rad * np.sin(ang)]),
                         closed=True, facecolor="#f4d7e1", edgecolor="#caa0b0", lw=0.45, alpha=0.55, zorder=2.4))
    ax.add_patch(Polygon(np.column_stack([cx_h + rx_h * rad * np.cos(ang), cy_h + ry_h * rad * np.sin(ang)]),
                         closed=True, facecolor="#f7dde6", edgecolor="#b87e93", lw=0.7, zorder=2.6))
    for fx, fy in [(-0.34, 0.25), (0.34, 0.20), (-0.20, -0.32), (0.32, -0.28)]:
        ax.add_patch(Ellipse((cx_h + fx * rx_h, cy_h + fy * ry_h), 3.3, 2.8, facecolor="#c39ac8", edgecolor="#8e5e99", lw=0.4, zorder=2.8))
    sp_xy = rng.uniform([-5.2, -4.4], [5.2, 4.4], (22, 2))
    sp_xy = sp_xy[np.hypot(sp_xy[:, 0] / 6.2, sp_xy[:, 1] / 5.2) < 0.95]
    ax.scatter(cx_h + sp_xy[:, 0], cy_h + sp_xy[:, 1], s=4.5, c=rng.choice([ROYAL, PURPLE, CRIMSON, TEAL], len(sp_xy)),
               edgecolors=WHITE, lw=0.25, zorder=3.2)
    ax.text(x1 + 22.8, Y0 + 27.5, "Visium &\n10-µm spots\n\nSerial slides\n(x,y) blind", ha="left", va="center",
            fontsize=4.5, color=INK, linespacing=1.18, zorder=3)
    ax.text(x1 + MW / 2, Y0 + 13.5, "One dominant clone per spot", ha="center", va="bottom",
            fontsize=4.6, color=MUTED, zorder=3)

    arrow(ax, (XS[0] + MW + 0.3, Y0 + 42.0), (XS[1] - 0.3, Y0 + 42.0), color=NAVY)

    # =========================================================================
    # MODULE 2: Receptor-Blind & Context Centring
    # =========================================================================
    mod_header(ax, XS[1], Y0, MW, "2", "Preprocess", ROYAL, "#f1f6fd",
               "tf.pp · prepare_spatial_emb")
    x2 = XS[1]

    # Top guard badges
    rbox(ax, x2 + 3.4, Y0 + 62.6, MW - 6.8, 7.6, fc="#fdeef0", ec="#e4a9b2", lw=0.55, r=1.2, zorder=2)
    ax.text(x2 + MW / 2, Y0 + 66.4, "× Strip IG / TCR genes\n(receptor-blind expression)", ha="center", va="center",
            fontsize=4.8, fontweight="bold", color="#9f1d32", linespacing=1.15, zorder=3)
    rbox(ax, x2 + 3.4, Y0 + 53.0, MW - 6.8, 7.8, fc="#f5f0fc", ec="#cfc0e8", lw=0.55, r=1.2, zorder=2)
    ax.text(x2 + MW / 2, Y0 + 56.9, "Spatial: B-intrinsic renorm.\n(removes stromal bystanders)", ha="center", va="center",
            fontsize=4.7, fontweight="bold", color=PURPLE, linespacing=1.15, zorder=3)

    # Context centring micro-visual (Raw shifted donors -> Centred origin 0)
    ax.text(x2 + MW / 2, Y0 + 50.6, "Context centring", ha="center", va="top",
            fontsize=5.3, fontweight="bold", color=NAVY)
    # Raw box
    rbox(ax, x2 + 4.2, Y0 + 35.8, MW - 8.4, 12.2, fc="#f8fafc", ec="#cfd8e3", lw=0.5, r=1.1, zorder=2)
    ax.add_patch(Ellipse((x2 + 12.6, Y0 + 43.8), 9.5, 4.4, angle=-12, facecolor=TEAL, alpha=0.22, zorder=2.3))
    ax.add_patch(Ellipse((x2 + 26.2, Y0 + 39.8), 9.5, 4.4, angle=-12, facecolor=ORANGE, alpha=0.24, zorder=2.3))
    ax.scatter(rng.normal(x2 + 12.6, 1.8, 12), rng.normal(Y0 + 43.8, 0.9, 12), s=4.0, color=TEAL, zorder=3)
    ax.scatter(rng.normal(x2 + 26.2, 1.8, 12), rng.normal(Y0 + 39.8, 0.9, 12), s=4.0, color=ORANGE, zorder=3)
    ax.text(x2 + MW - 5.2, Y0 + 47.0, r"Raw $x_i$", ha="right", va="top", fontsize=4.6, color=MUTED)

    arrow(ax, (x2 + MW / 2, Y0 + 35.6), (x2 + MW / 2, Y0 + 31.8), color=ROYAL, lw=0.9, ms=6.0)

    # Centred box
    rbox(ax, x2 + 4.2, Y0 + 19.2, MW - 8.4, 12.2, fc="#f8fafc", ec="#cfd8e3", lw=0.5, r=1.1, zorder=2)
    ax.plot([x2 + 6.0, x2 + MW - 6.0], [Y0 + 25.3, Y0 + 25.3], color="#ccd6e2", lw=0.5, ls="--", zorder=2.2)
    ax.plot([x2 + MW / 2, x2 + MW / 2], [Y0 + 20.2, Y0 + 30.4], color="#ccd6e2", lw=0.5, ls="--", zorder=2.2)
    ax.scatter(rng.normal(x2 + MW / 2, 2.0, 12), rng.normal(Y0 + 25.3, 1.0, 12), s=4.0, color=TEAL, alpha=0.85, zorder=3)
    ax.scatter(rng.normal(x2 + MW / 2, 2.0, 12), rng.normal(Y0 + 25.3, 1.0, 12), s=4.0, color=ORANGE, alpha=0.85, zorder=3)
    ax.scatter([x2 + MW / 2], [Y0 + 25.3], s=18, marker="+", color=INK, lw=0.9, zorder=4)
    ax.text(x2 + 5.2, Y0 + 30.4, r"Centred $z_i$", ha="left", va="top", fontsize=4.6, color=INK)

    rbox(ax, x2 + 4.2, Y0 + 12.0, MW - 8.4, 5.6, fc="#edf4fd", ec="#b9d2f2", lw=0.55, r=1.0, zorder=2.5)
    ax.text(x2 + MW / 2, Y0 + 14.8, r"$z_i = x_i - \mu_s$ (donor / slide)", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=NAVY, zorder=3)

    arrow(ax, (XS[1] + MW + 0.3, Y0 + 42.0), (XS[2] - 0.3, Y0 + 42.0), color=NAVY)

    # =========================================================================
    # MODULE 3: Hybrid Kernel & Adaptive BLUP Shrinkage (CORE ENGINE!)
    # =========================================================================
    mod_header(ax, XS[2], Y0, MW, "3", "Clone Profiles", TEAL, "#eff9f6",
               "clone_profiles(rep='hybrid')")
    x3 = XS[2]

    # Top half: Hybrid Gaussian Kernel (Multi-Scale ORF) + Exact Mean separating Bimodal vs Unimodal
    ax.text(x3 + MW / 2, Y0 + 70.6, "Hybrid Gaussian ORF + mean", ha="center", va="top",
            fontsize=5.2, fontweight="bold", color="#0f5c52")
    rbox(ax, x3 + 3.4, Y0 + 44.6, MW - 6.8, 23.6, fc="#f8fcfb", ec="#c3e3da", lw=0.55, r=1.3, zorder=2)
    xx = np.linspace(-1.0, 1.0, 80)
    px = x3 + 5.4 + (xx + 1.0) * 0.5 * (MW - 10.8)
    y_bi = 0.55 * np.exp(-((xx + 0.6) / 0.25) ** 2) + 0.55 * np.exp(-((xx - 0.6) / 0.25) ** 2)
    y_uni = 0.92 * np.exp(-((xx) / 0.25) ** 2)
    ax.fill_between(px, Y0 + 55.6, Y0 + 55.6 + y_bi * 8.6, color=ORANGE, alpha=0.26, zorder=2.5)
    ax.plot(px, Y0 + 55.6 + y_bi * 8.6, color=ORANGE, lw=1.0, zorder=3)
    ax.fill_between(px, Y0 + 55.6, Y0 + 55.6 + y_uni * 8.6, color=TEAL, alpha=0.22, zorder=2.4)
    ax.plot(px, Y0 + 55.6 + y_uni * 8.6, color=TEAL, lw=1.0, zorder=3)
    ax.plot([x3 + MW / 2, x3 + MW / 2], [Y0 + 55.2, Y0 + 65.5], color=INK, lw=0.55, ls="--", zorder=3.5)
    ax.text(x3 + 5.2, Y0 + 66.8, "Bridging", ha="left", va="top", fontsize=4.5, fontweight="bold", color=ORANGE)
    ax.text(x3 + MW - 5.2, Y0 + 66.8, "Unimodal", ha="right", va="top", fontsize=4.5, fontweight="bold", color=TEAL)
    # Separated stars in ORF space
    ax.scatter([x3 + 11.2], [Y0 + 50.8], s=36, marker="*", color=ORANGE, edgecolors=WHITE, lw=0.35, zorder=4)
    ax.scatter([x3 + MW - 11.2], [Y0 + 50.8], s=36, marker="*", color=TEAL, edgecolors=WHITE, lw=0.35, zorder=4)
    ax.annotate("", xy=(x3 + MW - 13.8, Y0 + 50.8), xytext=(x3 + 13.8, Y0 + 50.8),
                arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.7))
    ax.text(x3 + MW / 2, Y0 + 46.2, r"$\hat{\mu}_c=[\bar{z}_c,\bar{\phi}_{\sigma_1},\bar{\phi}_{\sigma_2}]$",
            ha="center", va="center", fontsize=5.2, fontweight="bold", color=NAVY)

    # Bottom half: 2-Way Adaptive BLUP Shrinkage curves
    ax.text(x3 + MW / 2, Y0 + 42.6, "Adaptive BLUP shrinkage", ha="center", va="top",
            fontsize=5.2, fontweight="bold", color="#0f5c52")
    rbox(ax, x3 + 3.4, Y0 + 12.0, MW - 6.8, 28.4, fc="#f8fcfb", ec="#c3e3da", lw=0.55, r=1.3, zorder=2)
    sx0, sy0, sw, sh = x3 + 7.5, Y0 + 21.8, MW - 13.0, 15.8
    ax.plot([sx0, sx0, sx0 + sw], [sy0 + sh, sy0, sy0], color=INK, lw=0.6, zorder=3)
    ns = np.linspace(2, 40, 80)
    nx = sx0 + (ns - 2) / 38.0 * sw
    ax.plot(nx, sy0 + (ns * 0.55) / (ns * 0.55 + 1.0) * sh, color=NAVY, lw=1.25, zorder=3.5)
    ax.plot(nx, sy0 + (ns * 0.16) / (ns * 0.16 + 1.0) * sh, color=ROYAL, lw=1.1, zorder=3.4)
    ax.plot(nx, np.full_like(nx, sy0 + 0.5), color="#94a3b8", lw=0.85, ls="--", zorder=3.2)
    ax.scatter([sx0], [sy0 + (2 * 0.16) / (2 * 0.16 + 1.0) * sh], s=16, color=AMBER, edgecolors=WHITE, lw=0.35, zorder=4)
    ax.text(sx0 + sw * 0.68, sy0 + sh + 0.3, r"high $\tau_j^2$", ha="center", va="bottom", fontsize=4.2, fontweight="bold", color=NAVY)
    ax.text(sx0 + sw - 0.5, sy0 + 1.5, r"$\tau_j^2=0$ zeroed", ha="right", va="bottom", fontsize=4.0, color=MUTED, style="italic")
    ax.text(sx0 + sw / 2, sy0 - 1.5, "Clone size n_c (all ≥ 2 kept)", ha="center", va="top", fontsize=4.3, color=INK)
    ax.text(sx0 - 1.5, sy0 + sh / 2, r"$\lambda_{c,j}$", ha="right", va="center", fontsize=5.0, color=INK)
    ax.text(x3 + MW / 2, Y0 + 14.8, "Auto: state_spread · bridging_score", ha="center", va="center",
            fontsize=4.5, fontweight="bold", color=PURPLE)

    arrow(ax, (XS[2] + MW + 0.3, Y0 + 42.0), (XS[3] - 0.3, Y0 + 42.0), color=NAVY)

    # =========================================================================
    # MODULE 4: Clone Space & Calibrated Inference
    # =========================================================================
    mod_header(ax, XS[3], Y0, MW, "4", "Map & Test", AMBER, "#fdf8ef",
               "embed · coherence · programmes")
    x4 = XS[3]

    # Top half: Auto-tuned Clone Map + Bootstrap Programmes
    rbox(ax, x4 + 3.4, Y0 + 41.2, MW - 6.8, 29.2, fc="#fffdf9", ec="#edd9b4", lw=0.55, r=1.3, zorder=2)
    ax.text(x4 + MW / 2, Y0 + 69.0, "Auto-tuned Clone Map", ha="center", va="top",
            fontsize=5.3, fontweight="bold", color="#92400e")
    # Mini 3-branch clone map
    hub = (x4 + 19.4, Y0 + 54.0)
    for (ex, ey, col) in [(x4 + 10.2, Y0 + 62.0, ROYAL), (x4 + 28.6, Y0 + 61.5, TEAL), (x4 + 26.8, Y0 + 46.8, CRIMSON)]:
        tt = np.linspace(0.1, 1.0, 14)
        px_m = hub[0] + (ex - hub[0]) * tt + rng.normal(0, 1.1, len(tt))
        py_m = hub[1] + (ey - hub[1]) * tt + rng.normal(0, 1.0, len(tt))
        ax.scatter(px_m, py_m, s=rng.uniform(5, 22, len(tt)), color=col, alpha=0.82, edgecolors=WHITE, lw=0.25, zorder=3.5)
    ax.text(x4 + MW / 2, Y0 + 42.6, "Clone UMAP · 2D/3D FeatureMAP", ha="center", va="bottom", fontsize=4.5, color=MUTED)

    # Bottom half: Within-Sample Permutation Clonal Coherence + Bootstrap Stability
    rbox(ax, x4 + 3.4, Y0 + 12.0, MW - 6.8, 27.2, fc="#fffdf9", ec="#edd9b4", lw=0.55, r=1.3, zorder=2)
    ax.text(x4 + MW / 2, Y0 + 37.8, "Calibrated Clonal ICC", ha="center", va="top",
            fontsize=5.3, fontweight="bold", color="#92400e")
    hx, hy, hw, hh = x4 + 6.5, Y0 + 21.5, MW - 13.0, 12.2
    ax.plot([hx, hx + hw], [hy, hy], color=INK, lw=0.55, zorder=3)
    for bi, bh in enumerate([0.15, 0.50, 0.95, 1.0, 0.72, 0.35, 0.12]):
        ax.add_patch(Rectangle((hx + 0.5 + bi * 1.15, hy), 0.9, bh * (hh - 2.0), facecolor="#a7b4c4", edgecolor="none", zorder=3))
    ox = hx + hw - 2.2
    ax.plot([ox, ox], [hy, hy + hh - 1.5], color=NAVY, lw=1.4, zorder=4)
    ax.scatter([ox], [hy + hh - 1.5], s=18, color=NAVY, zorder=5)
    ax.text(ox, hy + hh - 0.5, "Obs", ha="center", va="bottom", fontsize=4.5, fontweight="bold", color=NAVY)
    ax.text(hx + 4.5, hy + hh - 0.8, "Null", ha="center", va="bottom", fontsize=4.5, color=MUTED)
    ax.text(x4 + MW / 2, Y0 + 17.5, "Permuted within sample / slide", ha="center", va="center", fontsize=4.4, color=INK)
    ax.text(x4 + MW / 2, Y0 + 14.0, "Zero pseudoreplication · bootstrap", ha="center", va="center",
            fontsize=4.3, fontweight="bold", color="#92400e")

    arrow(ax, (XS[3] + MW + 0.3, Y0 + 42.0), (XS[4] - 0.3, Y0 + 42.0), color=NAVY)

    # =========================================================================
    # MODULE 5: Discovery, Interpretability & Spatial Reconstruction
    # =========================================================================
    mod_header(ax, XS[4], Y0, MW, "5", "Discover", PURPLE, "#f6f2fb",
               "explain · trajectory · spatial")
    x5 = XS[4]

    # Strip 1: Open-box linear gene attribution (explain_profiles)
    rbox(ax, x5 + 3.4, Y0 + 53.0, MW - 6.8, 17.6, fc="#fcfaff", ec="#d7c9eb", lw=0.55, r=1.2, zorder=2)
    ax.text(x5 + 5.0, Y0 + 69.2, "Open-box attribution", ha="left", va="top", fontsize=4.9, fontweight="bold", color=PURPLE)
    ax.text(x5 + MW - 4.8, Y0 + 69.2, "92% R²", ha="right", va="top", fontsize=4.8, fontweight="bold", color=TEAL)
    bz = x5 + 22.8
    ax.plot([bz, bz], [Y0 + 54.8, Y0 + 64.5], color=INK, lw=0.5, zorder=3)
    for gnm, gv, gc, gy in [("BCL6", -7.5, ROYAL, Y0 + 63.0), ("MKI67", -5.2, ROYAL, Y0 + 60.2),
                            ("PRDM1", +8.5, CRIMSON, Y0 + 57.4), ("XBP1", +6.8, CRIMSON, Y0 + 54.8 + 0.4)]:
        ax.text(x5 + 14.2, gy, gnm, ha="right", va="center", fontsize=4.2, style="italic", color=INK)
        ax.add_patch(Rectangle((bz + gv if gv < 0 else bz, gy - 0.75), abs(gv), 1.5, facecolor=gc, alpha=0.86, edgecolor="none", zorder=3.5))

    # Strip 2: Geodesic branching trajectories
    rbox(ax, x5 + 3.4, Y0 + 33.4, MW - 6.8, 17.8, fc="#fcfaff", ec="#d7c9eb", lw=0.55, r=1.2, zorder=2)
    ax.text(x5 + 5.0, Y0 + 49.8, "Branch trajectories", ha="left", va="top", fontsize=4.9, fontweight="bold", color=PURPLE)
    tx5 = np.linspace(0, 1, 25)
    gx5, gy5, gw5, gh5 = x5 + 6.0, Y0 + 36.2, MW - 12.0, 9.6
    ax.plot([gx5, gx5, gx5 + gw5], [gy5 + gh5, gy5, gy5], color=INK, lw=0.5, zorder=3)
    ax.plot(gx5 + tx5 * gw5, gy5 + (tx5 ** 0.75) * gh5 * 0.92, color=ORANGE, lw=1.1, zorder=4)
    ax.plot(gx5 + tx5 * gw5, gy5 + (tx5 ** 1.35) * gh5 * 0.80, color=ROYAL, lw=1.0, ls="--", zorder=4)
    ax.text(gx5 + 1.0, gy5 + gh5 - 0.4, "5'→3' CSR", ha="left", va="top", fontsize=4.2, fontweight="bold", color=ORANGE)
    ax.text(gx5 + gw5 - 0.5, gy5 + 1.0, "V-SHM / fate", ha="right", va="bottom", fontsize=4.2, fontweight="bold", color=ROYAL)

    # Strip 3: Spatial V(D)J Tissue Reconstruction + Bridges + 3D Persistence
    rbox(ax, x5 + 3.4, Y0 + 12.0, MW - 6.8, 19.6, fc="#fcfaff", ec="#d7c9eb", lw=0.55, r=1.2, zorder=2)
    ax.text(x5 + 5.0, Y0 + 30.2, "Spatial V(D)J tissue", ha="left", va="top", fontsize=4.9, fontweight="bold", color=PURPLE)
    # Mini H&E painted by PC1 on left + bullets on right
    cx5, cy5 = x5 + 11.8, Y0 + 20.6
    ax.add_patch(Ellipse((cx5, cy5), 11.4, 9.6, facecolor="#f7dde6", edgecolor="#b87e93", lw=0.65, zorder=2.5))
    ax.add_patch(Ellipse((cx5 - 2.2, cy5 + 1.6), 3.6, 3.0, facecolor="#1f6feb", alpha=0.80, edgecolor=WHITE, lw=0.35, zorder=3))
    ax.add_patch(Ellipse((cx5 + 2.3, cy5 - 1.3), 3.4, 2.8, facecolor="#1f6feb", alpha=0.80, edgecolor=WHITE, lw=0.35, zorder=3))
    ax.scatter([cx5 - 2.0, cx5 + 0.1, cx5 + 2.5], [cy5 + 1.5, cy5 + 0.3, cy5 + 2.5],
               s=10, c=[ROYAL, "#eab308", CRIMSON], edgecolors=INK, lw=0.45, zorder=4)
    ax.plot([cx5 - 2.0, cx5 + 0.1, cx5 + 2.5], [cy5 + 1.5, cy5 + 0.3, cy5 + 2.5], color=INK, lw=0.7, ls="--", zorder=3.6)
    ax.text(x5 + 19.4, Y0 + 20.8, "H&E microanatomy\n0-spot co-loc.\n3D persistence\nPython ≡ R",
            ha="left", va="center", fontsize=4.35, color=INK, linespacing=1.25, zorder=3)

    for ext in ("png", "svg"):
        p = OUT_DIR / f"threadfin_workflow.{ext}"
        fig.savefig(p, dpi=300, facecolor=WHITE)
        print(f"Wrote {p} ({p.stat().st_size / 1024:.1f} KB)")
    plt.close(fig)


if __name__ == "__main__":
    main()
