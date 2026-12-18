#!/usr/bin/env python3
"""Generate clean spaclone-style architecture schematic for docs/_static/threadfin_workflow.png.

Strictly obeys plotting_style.md: zero figure title banner, zero bottom footnotes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "threadfin_workflow.png"

NAVY = "#1b365d"
BLUE = "#245c9b"
BLUE_BG = "#edf4fc"
TEAL = "#136f63"
TEAL_BG = "#e8f6f3"
AMBER = "#b85c14"
AMBER_BG = "#fdf4eb"
VIOLET = "#5a4291"
VIOLET_BG = "#f2eef9"
SLATE = "#3c4858"
SLATE_BG = "#f4f6f8"
BORDER = "#b8c4d4"
INK = "#1a202c"
MUTED = "#4a5568"


def draw_box(ax, x, y, w, h, header, body_lines, funcs, edge_col, fill_col, header_col):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.020",
        facecolor=fill_col, edgecolor=edge_col, linewidth=1.4, zorder=2,
    )
    ax.add_patch(box)
    # Header bar pill
    hdr_h = 0.068
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=header_col, edgecolor="none", zorder=3,
    )
    ax.add_patch(hdr)
    ax.text(
        x + 0.014, y + h - hdr_h / 2.0 + 0.002, header,
        color="white", fontsize=9.2, fontweight="bold", va="center", ha="left", zorder=4,
    )
    # Body bullet lines (tighter spacing for wrapped continuation lines)
    cur_y = y + h - hdr_h - 0.028
    for idx, ln in enumerate(body_lines):
        ax.text(x + 0.014, cur_y, ln, color=INK, fontsize=8.0, va="top", ha="left", zorder=4)
        next_is_cont = (idx + 1 < len(body_lines)) and body_lines[idx + 1].startswith("  ")
        cur_y -= 0.036 if next_is_cont else 0.048
    # Monospace function line at bottom
    if funcs:
        ax.text(
            x + 0.014, y + 0.018, funcs,
            color=edge_col, fontsize=7.0, family="monospace", fontweight="bold",
            va="bottom", ha="left", zorder=4,
        )


def arrow(ax, x0, y0, x1, y1, col=SLATE):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=6,head_width=3.8",
        color=col, linewidth=1.5, connectionstyle="arc3,rad=0.0", zorder=5,
    )
    ax.add_patch(arr)


def main() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 6.2), dpi=300, facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ---------------- TOP ROW: Core Pipeline (Inputs -> Step 1 -> Step 2) ----------------
    draw_box(
        ax, 0.018, 0.56, 0.285, 0.39,
        "1. Single-cell & Spatial V(D)J inputs",
        [
            "• scRNA-seq + paired BCR/TCR or barcodes",
            "• Spatial V(D)J spots/beads (Visium, 10 µm",
            "  AIR-SPACE, SIRUP) + dominant clone/spot",
            "• donor_key + nuisance sample_key / section",
        ],
        "tf.read_contigs() · tf.sp.assign_dominant_clones()",
        SLATE, SLATE_BG, NAVY,
    )

    draw_box(
        ax, 0.352, 0.56, 0.295, 0.39,
        "2. Receptor-blind & bystander-clean",
        [
            "• Strip all IG & TCR V/D/J/C transcripts",
            "• Spatial: B/lineage-intrinsic panel norm",
            "  eliminating stromal bystander mixing",
            "• 30-PC state manifold (or frozen transfer)",
        ],
        "tf.pp.prepare_embedding() · tf.sp.prepare_spatial_embedding()",
        BLUE, BLUE_BG, BLUE,
    )

    draw_box(
        ax, 0.696, 0.56, 0.286, 0.39,
        "3. Hybrid empirical-Bayes profiles",
        [
            "• Context-centred exact mean + multi-scale",
            "  Orthogonal Random Fourier Features (ORF)",
            "• Empirical-Bayes BLUP shrinkage (≥2 cells)",
            "• Adds state_spread & bridging_score",
        ],
        "tf.tl.clone_profiles(representation='hybrid')",
        TEAL, TEAL_BG, TEAL,
    )

    arrow(ax, 0.315, 0.755, 0.340, 0.755, NAVY)
    arrow(ax, 0.659, 0.755, 0.684, 0.755, BLUE)

    # Vertical connector down from Step 3 to Bottom Row
    arrow(ax, 0.839, 0.548, 0.839, 0.455, TEAL)
    # Horizontal bus connecting Step 3 output across all 3 bottom analysis blocks
    ax.plot([0.160, 0.839], [0.495, 0.495], color=TEAL, lw=1.4, zorder=4)
    arrow(ax, 0.160, 0.495, 0.160, 0.455, TEAL)
    arrow(ax, 0.498, 0.495, 0.498, 0.455, TEAL)

    # ---------------- BOTTOM ROW: Testing, Visualization & Downstream Inference ----------------
    draw_box(
        ax, 0.018, 0.05, 0.285, 0.39,
        "4. Clonal coherence test",
        [
            "• Observed clonal ICC = τ² / (τ² + σ²)",
            "• Tested against clone labels shuffled",
            "  strictly within strata_key (sample/library)",
            "• Separates true clonal signal from batch",
        ],
        "tf.tl.clonal_coherence() · tf.pl.coherence()",
        AMBER, AMBER_BG, AMBER,
    )

    draw_box(
        ax, 0.352, 0.05, 0.295, 0.39,
        "5. Maps, trajectories & programmes",
        [
            "• Auto-tuned Clone UMAP & 2D/3D FeatureMAP",
            "• Geodesic pseudotime & branch dynamics",
            "• Leiden programmes + Gaussian split test",
            "  & within-clone bootstrap Jaccard stability",
        ],
        "tf.tl.embed_clones() · clone_pseudotime() · find_programmes()",
        BLUE, BLUE_BG, BLUE,
    )

    draw_box(
        ax, 0.696, 0.05, 0.286, 0.39,
        "6. Interpretability & Spatial V(D)J",
        [
            "• Non-IG driving genes & >92% linear R²",
            "• Label R², memory, export lag, heritability",
            "• Zero-shared-spot spatial co-localization,",
            "  3-D serial persistence & tissue bridges",
        ],
        "tf.tl.explain_profiles() · tf.sp.run_spatial() · threadfinR",
        VIOLET, VIOLET_BG, VIOLET,
    )

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(OUT, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved clean workflow diagram -> {OUT}")


if __name__ == "__main__":
    main()
