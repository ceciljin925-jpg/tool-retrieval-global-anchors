"""Generate all 9 publication-grade vector figures for the TMLR manuscript.

Main Body Figures:
  fig01_method_overview         : Method overview & contrastive denominator geometry (L0 vs L+ vs Lrand)
  fig02_fixed_policies          : Fixed-recipe 6-policy reversal on ToolRet 44,453-tool catalog (E5, seeds 42-44)
  fig03_duplication_mechanism   : Catalog duplication forensics & low repair dosage (4-panel)
  fig04_dual_encoder_main       : Flagship 2x4 grid: E5 & BGE x 3 objectives x 2 sources across 4 core benchmarks
  fig05_mechanism_contrasts     : Direct BM25 recovery & interaction forest plot with group CI + 5-seed Student-t CI

Appendix Figures:
  figA1_selected_bfcl_decomp    : Locked 5-seed BFCL selected-pipeline contrasts + E5 seed-set decomposition
  figA2_dev_trajectories        : Development-grid 36 trajectories (312 / 625 / 1,250 updates)
  figA3_cross_task_heatmap      : 7-benchmark cross-task performance & within-task ranking matrix
  figA4_quality_latency         : Five-seed retrieval quality vs single-query synchronous inference latency

All data read strictly read-only from verified study archives.
Outputs: vector PDF + 300 DPI PNG in the configured output directory (default: ./figures).
"""
from __future__ import annotations

import csv
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

# ---------------------------------------------------------------------------
# Paths (configurable via environment variables; defaults point to repo layout)
# ---------------------------------------------------------------------------
import os
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TMLR_AB = pathlib.Path(os.environ.get("TRGA_RESULTS_DIR", str(REPO_ROOT / "results")))
CODEX_AUDIT_DSM = pathlib.Path(os.environ.get("TRGA_AUDIT_DIR", str(REPO_ROOT / "derived_results")))
OLD_SUPP = pathlib.Path(os.environ.get("TRGA_PRIOR_EVIDENCE_DIR", str(REPO_ROOT / "prior_evidence")))
RES_DIR = OLD_SUPP / "original_study_evidence" / "results_analysis"
NEG_DIR = OLD_SUPP / "original_study_evidence" / "negative_analysis"

OUT_DIR = pathlib.Path(os.environ.get("TRGA_FIGURES_OUT", str(REPO_ROOT / "figures")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Palette & Typography (Print-safe, colorblind-safe, TMLR 6.5in textwidth)
# ---------------------------------------------------------------------------
C_NAVY = "#1F4E79"       # Random (R_ID) / L+ accent
C_BRICK = "#A63429"      # BM25 (B_ID)
C_TEAL = "#1B7A72"       # L_rand accent
C_SLATE = "#3B5998"      # Secondary accent
C_CHARCOAL = "#222222"   # Primary dark ink
C_GRAY = "#666666"       # Secondary muted text / baselines
C_LGRAY = "#B8B8B8"      # Faint trajectories
C_BG_TINT = "#F5F7FA"    # Subtle architectural fill for Fig 1 only
C_BG_WARM = "#FDF6F5"    # Subtle warm fill for Fig 1 L0 only
C_BG_TEAL = "#F2F9F8"    # Subtle teal fill for Fig 1 Lrand only

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.72,
    "grid.linewidth": 0.45,
    "grid.color": "#E2E2E2",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def fmt_signed(val: float, dec: int = 2) -> str:
    return f"{val:+.{dec}f}".replace("-", "\u2212")


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(
            OUT_DIR / f"{stem}.{ext}",
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.06,
            facecolor="white",
        )
    plt.close(fig)


# Load shared verified datasets
dsm = json.loads(CODEX_AUDIT_DSM.read_text(encoding="utf-8"))
tmlr_cells = read_csv(TMLR_AB / "cells_all_datasets.csv")
tmlr_contrasts = read_csv(TMLR_AB / "contrasts_all_datasets.csv")
tmlr_baselines = read_csv(TMLR_AB / "reference_baselines_mcp.csv")


def get_cell(ds: str, fam: str, pol: str, obj: str, metric: str) -> dict[str, str]:
    return next(
        r for r in tmlr_cells
        if r["dataset"] == ds and r["family"] == fam and r["policy"] == pol
        and r["objective"] == obj and r["metric"] == metric
    )


def get_contrast(ds: str, fam: str, contrast: str, metric: str) -> dict[str, str]:
    return next(
        r for r in tmlr_contrasts
        if r["dataset"] == ds and r["family"] == fam
        and r["contrast"] == contrast and r["metric"] == metric
    )


def get_mcp_base(ds: str, run_id: str, metric: str) -> float:
    r = next(x for x in tmlr_baselines if x["dataset"] == ds and x["run_id"] == run_id)
    return float(r[metric])


# ===========================================================================
# FIGURE 1 (Main Body): Method Overview & Contrastive Denominator Geometry
# ===========================================================================
def make_fig01() -> None:
    fig = plt.figure(figsize=(6.5, 3.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.18)

    # --- Left panel: Contrastive Denominator Design ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_axis_off()
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 10)
    ax.set_title(r"(a) Contrastive Denominators (Microbatch $B=8$)",
                 loc="left", fontsize=8.9, fontweight="bold", pad=6)

    def rbox(axis, x, y, w, h, fc="white", ec=C_CHARCOAL, lw=0.85, ls="-", r=0.18):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.04,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        axis.add_patch(p)
        return p

    # Row 1: L0
    rbox(ax, 0.15, 7.00, 11.05, 2.60, fc=C_BG_WARM, ec=C_BRICK, lw=0.9)
    ax.text(0.42, 9.20, r"$L_0$: Explicit $1+4$ Cross-Entropy (5 logits)",
            fontsize=8.0, fontweight="bold", color=C_BRICK, va="center")
    rbox(ax, 0.45, 7.98, 1.55, 0.78, fc=C_NAVY, ec=C_NAVY, lw=0.8, r=0.12)
    ax.text(1.225, 8.37, r"Pos $p_i$", color="white", fontsize=7.4, ha="center", va="center", fontweight="bold")
    for k in range(4):
        xk = 2.25 + k * 1.15
        rbox(ax, xk, 7.98, 1.00, 0.78, fc="white", ec=C_BRICK, lw=0.85, r=0.12)
        ax.text(xk + 0.50, 8.37, rf"$n_{{i{k+1}}}$", color=C_BRICK, fontsize=7.4, ha="center", va="center")
    ax.text(7.05, 8.37, "No extra candidates", color=C_GRAY, fontsize=7.2, ha="left", va="center", style="italic")
    ax.text(0.42, 7.36, "BM25: 4 negatives from lexical Top-50 (no global anchors).",
            fontsize=7.1, color="#4A201D", va="center")

    # Row 2: L+
    rbox(ax, 0.15, 3.62, 11.05, 2.98, fc=C_BG_TINT, ec=C_NAVY, lw=0.9)
    ax.text(0.42, 6.22, r"$L_+$: $1+4$ + Masked In-Batch Positives ($\bar{k} = 6.99$)",
            fontsize=7.8, fontweight="bold", color=C_NAVY, va="center")
    rbox(ax, 0.45, 4.96, 1.55, 0.78, fc=C_NAVY, ec=C_NAVY, lw=0.8, r=0.12)
    ax.text(1.225, 5.35, r"Pos $p_i$", color="white", fontsize=7.4, ha="center", va="center", fontweight="bold")
    for k in range(4):
        xk = 2.22 + k * 0.88
        rbox(ax, xk, 4.96, 0.76, 0.78, fc="white", ec=C_CHARCOAL, lw=0.75, r=0.12)
        ax.text(xk + 0.38, 5.35, rf"$n_{{i{k+1}}}$", color=C_CHARCOAL, fontsize=7.2, ha="center", va="center")
    ax.text(5.92, 5.35, "+", fontsize=8.6, fontweight="bold", ha="center", va="center", color=C_NAVY)
    rbox(ax, 6.22, 4.96, 4.72, 0.78, fc="#DCE7F3", ec=C_NAVY, lw=0.85, r=0.12)
    ax.text(8.58, 5.35, r"$\{p_j\}_{j \neq i}$ ($k_i \leq 7$, masked)",
            color=C_NAVY, fontsize=7.0, ha="center", va="center", fontweight="bold")
    ax.text(0.42, 4.35, "Reuses other rows' positives (gradients intact; no detach).",
            fontsize=7.0, color="#1D354D", va="center")
    ax.text(0.42, 3.90, "Confounds global count expansion with active-positive content.",
            fontsize=6.9, color=C_GRAY, va="center", style="italic")

    # Row 3: L_rand
    rbox(ax, 0.15, 0.24, 11.05, 2.98, fc=C_BG_TEAL, ec=C_TEAL, lw=0.95)
    ax.text(0.42, 2.84, r"$L_{\mathrm{rand}}$: $1+4$ + Count-Matched Random Pool ($\bar{k} = 6.99$)",
            fontsize=7.7, fontweight="bold", color=C_TEAL, va="center")
    rbox(ax, 0.45, 1.58, 1.55, 0.78, fc=C_NAVY, ec=C_NAVY, lw=0.8, r=0.12)
    ax.text(1.225, 1.97, r"Pos $p_i$", color="white", fontsize=7.4, ha="center", va="center", fontweight="bold")
    for k in range(4):
        xk = 2.22 + k * 0.88
        rbox(ax, xk, 1.58, 0.76, 0.78, fc="white", ec=C_CHARCOAL, lw=0.75, r=0.12)
        ax.text(xk + 0.38, 1.97, rf"$n_{{i{k+1}}}$", color=C_CHARCOAL, fontsize=7.2, ha="center", va="center")
    ax.text(5.92, 1.97, "+", fontsize=8.6, fontweight="bold", ha="center", va="center", color=C_TEAL)
    rbox(ax, 6.22, 1.58, 4.72, 0.78, fc="#D3ECE9", ec=C_TEAL, lw=0.85, r=0.12)
    ax.text(8.58, 1.97, r"10-tool pool (exact $k_i$)",
            color=C_TEAL, fontsize=7.0, ha="center", va="center", fontweight="bold")
    ax.text(0.42, 0.97, "Uniform over 41,727 catalog IDs; gradients intact; identical mask.",
            fontsize=7.0, color="#134E48", va="center")
    ax.text(0.42, 0.52, "0 count mismatches / 400,000 exposures (isolates anchoring).",
            fontsize=7.0, color=C_TEAL, va="center", fontweight="bold")

    # --- Right panel: Representation Geometry (2 stacked conceptual circles) ---
    gs_r = gs[0, 1].subgridspec(2, 1, hspace=0.25)

    # Top right: L0 BM25 local-only collapse
    ax_t = fig.add_subplot(gs_r[0, 0])
    ax_t.set_axis_off()
    ax_t.set_xlim(-1.50, 1.50)
    ax_t.set_ylim(-1.24, 1.18)
    ax_t.set_aspect("equal")
    ax_t.set_title("(b) Hypersphere Geometry (BM25)", loc="left", fontsize=8.9, fontweight="bold", pad=6)

    ax_t.add_patch(Circle((0, 0), 0.90, fill=True, facecolor="#FCFCFC", edgecolor="#888888", lw=0.85, ls="--"))
    ax_t.scatter([0.0], [0.66], s=40, color=C_NAVY, marker="*", zorder=5)
    ax_t.text(0.11, 0.69, r"$q_i, p_i$", fontsize=7.3, color=C_NAVY, fontweight="bold")
    loc_pts = [(-0.27, 0.50), (0.27, 0.47), (-0.17, 0.33), (0.21, 0.30)]
    ax_t.scatter([p[0] for p in loc_pts], [p[1] for p in loc_pts], s=18, color=C_BRICK, marker="s", zorder=4)
    for lx, ly in loc_pts[:2]:
        ax_t.annotate("", xy=(lx * 1.28, ly - 0.12), xytext=(lx, ly),
                      arrowprops=dict(arrowstyle="->", color=C_BRICK, lw=0.75))
    drift_pts = [(-0.54, -0.19), (0.51, -0.17), (-0.29, -0.44), (0.33, -0.41), (0.0, -0.57), (-0.63, 0.14), (0.61, 0.11)]
    ax_t.scatter([p[0] for p in drift_pts], [p[1] for p in drift_pts], s=15, color="#888888", marker="o", alpha=0.85, zorder=3)
    for dx, dy in [(-0.54, -0.19), (0.51, -0.17), (0.0, -0.57)]:
        ax_t.annotate("", xy=(dx * 0.52, dy * 0.35 + 0.24), xytext=(dx, dy),
                      arrowprops=dict(arrowstyle="->", color="#777777", lw=0.7, ls=":"))
    ax_t.text(0.0, -1.10, r"$L_0$: local push; distant tools drift",
              ha="center", va="center", fontsize=7.1, color=C_BRICK, fontweight="bold")

    # Bottom right: L+ / L_rand restored global separation
    ax_b = fig.add_subplot(gs_r[1, 0])
    ax_b.set_axis_off()
    ax_b.set_xlim(-1.50, 1.50)
    ax_b.set_ylim(-1.24, 1.15)
    ax_b.set_aspect("equal")

    ax_b.add_patch(Circle((0, 0), 0.90, fill=True, facecolor="#FCFCFC", edgecolor="#888888", lw=0.85, ls="--"))
    ax_b.scatter([0.0], [0.70], s=40, color=C_NAVY, marker="*", zorder=5)
    ax_b.text(0.11, 0.72, r"$q_i, p_i$", fontsize=7.3, color=C_NAVY, fontweight="bold")
    loc_pts2 = [(-0.33, 0.43), (0.33, 0.41), (-0.21, 0.27), (0.23, 0.25)]
    ax_b.scatter([p[0] for p in loc_pts2], [p[1] for p in loc_pts2], s=18, color=C_BRICK, marker="s", zorder=4)
    anc_pts = [(-0.66, -0.14), (0.66, -0.14), (-0.50, -0.54), (0.50, -0.54), (0.0, -0.74), (-0.73, 0.19), (0.73, 0.19)]
    ax_b.scatter([p[0] for p in anc_pts], [p[1] for p in anc_pts], s=20, color=C_TEAL, marker="^", zorder=4)
    for axp, ayp in [(-0.50, -0.54), (0.50, -0.54), (0.0, -0.74)]:
        ax_b.annotate("", xy=(axp * 1.14, ayp * 1.14), xytext=(axp * 0.77, ayp * 0.77),
                      arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))
    ax_b.text(0.0, -1.10, r"$L_+ / L_{\mathrm{rand}}$: global anchors separate",
              ha="center", va="center", fontsize=7.1, color=C_TEAL, fontweight="bold")

    handles = [
        Line2D([], [], color=C_NAVY, marker="*", ms=5.8, ls="none", label="Pos"),
        Line2D([], [], color=C_BRICK, marker="s", ms=4.0, ls="none", label="BM25"),
        Line2D([], [], color=C_TEAL, marker="^", ms=4.3, ls="none", label="Anchor"),
    ]
    ax_b.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, 1.21),
                ncol=3, frameon=False, fontsize=7.0, handletextpad=0.18, columnspacing=0.6)

    save_fig(fig, "fig01_method_overview")


# ===========================================================================
# FIGURE 2 (Main Body): Fixed-recipe 6-policy pooled Recall@5 (E5, 625 updates)
# ===========================================================================
def make_fig02() -> None:
    src = dsm["figures"]["fig1_fixed_budget_pooled"]
    order = ["R_ID", "R_UNIQUE", "MIXED_2R2B", "DENSE_STATIC", "B_ID", "B_UNIQUE"]
    labels = {
        "R_ID": "Random",
        "R_UNIQUE": "Random-Unique",
        "MIXED_2R2B": "Mixed (2R + 2B)",
        "DENSE_STATIC": "Dense-Static",
        "B_ID": "BM25",
        "B_UNIQUE": "BM25-Unique",
    }
    col_map = {
        "R_ID": C_NAVY, "R_UNIQUE": C_NAVY,
        "MIXED_2R2B": C_CHARCOAL, "DENSE_STATIC": C_CHARCOAL,
        "B_ID": C_BRICK, "B_UNIQUE": C_BRICK,
    }
    vals_by_pol = dict(zip(src["policies"], src["values"]))

    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    ys = np.arange(len(order))[::-1]
    for y, pol in zip(ys, order):
        v = vals_by_pol[pol]
        seeds = np.array(v["per_seed"]) * 100.0
        mean = v["mean"] * 100.0
        sd = v["sample_sd"] * 100.0
        col = col_map[pol]
        ax.scatter(seeds, y + np.array([-0.10, 0.0, 0.10]), s=18, color="#999999", zorder=2,
                   label="Individual seed (42–44)" if pol == order[0] else None)
        ax.errorbar(mean, y, xerr=sd, fmt="D", ms=4.8, color=col, lw=1.25, capsize=3, zorder=3,
                    label="Three-seed mean ± SD" if pol == order[0] else None)
        ax.text(41.8, y, f"{mean:.2f}% ± {sd:.2f}%", va="center", ha="left", fontsize=8.4, color=C_CHARCOAL)

    ax.axvline(29.65, color=C_GRAY, linestyle="--", linewidth=0.95, zorder=1)
    ax.text(29.90, 0.05, "Untuned E5\n(29.65%)", fontsize=7.8, color=C_GRAY, va="bottom", ha="left")

    ax.set_yticks(ys, [labels[p] for p in order])
    ax.set_xlim(22.5, 41.4)
    ax.set_xticks([25, 30, 35, 40])
    ax.set_xlabel("ToolRet Pooled Recall@5 (%)")
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=8.0)
    fig.subplots_adjust(left=0.22, right=0.81, top=0.95, bottom=0.17)
    save_fig(fig, "fig02_fixed_policies")


# ===========================================================================
# FIGURE 3 (Main Body): 4-panel Input-Duplication & Minimal Repair Forensics
# ===========================================================================
def make_fig03() -> None:
    cells = read_csv(NEG_DIR / "policy_seed_input_diagnostics.csv")
    summary = read_csv(NEG_DIR / "policy_summary_for_paper.csv")
    expected = read_csv(NEG_DIR / "sampling_collision_probability_summary.csv")
    repairs = read_csv(NEG_DIR / "replacement_slot_posthoc.csv")

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.25), gridspec_kw={"width_ratios": [1.0, 1.10]})
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.10, top=0.92, hspace=0.50, wspace=0.45)
    a, b, c, d = axes.ravel()

    # Panel A: Schema aliases diagram
    a.set_axis_off()
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_title("(a) Schema Aliases Yield Identical Inputs", loc="left", fontsize=9.2, fontweight="bold", pad=8)

    def box(x, y, w, h, text, fc="white", ec=C_CHARCOAL):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.018", lw=0.85, edgecolor=ec, facecolor=fc))
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8)

    box(0.02, 0.62, 0.43, 0.25, "Tool ID 1\nname /\ndescription", fc=C_BG_TINT, ec=C_NAVY)
    box(0.55, 0.62, 0.43, 0.25, "Tool ID 2\napi_name /\napi_description", fc=C_BG_WARM, ec=C_BRICK)
    box(0.06, 0.24, 0.88, 0.25, "Byte-identical after key normalization;\nexact same serialized text & tokens", fc="#FAFAFA")
    for x in (0.235, 0.765):
        a.annotate("", xy=(0.50, 0.505), xytext=(x, 0.61),
                   arrowprops={"arrowstyle": "->", "lw": 0.95, "color": C_CHARCOAL})
    a.text(0.50, 0.94, "10,610 two-ID equivalence classes", ha="center", va="center", fontsize=8.0, style="italic")
    a.text(0.50, 0.12, "41,727 IDs → 31,117 inputs (25.43% redundant)", ha="center", fontsize=7.6, fontweight="bold")
    a.text(0.50, 0.00, "Uniform-ID draws weight pairs 2× singletons", ha="center", fontsize=7.4, color=C_GRAY)

    # Panel B: Within-list repetition across 6 seeds vs exact combinatorial expectation
    policies = ["R_ID", "B_ID", "R_UNIQUE", "B_UNIQUE", "MIXED_2R2B", "DENSE_STATIC"]
    labels = ["Random", "BM25", "Random-Unique", "BM25-Unique", "Mixed (2R+2B)", "Dense-Static"]
    for i, pol in enumerate(policies):
        selected = sorted([r for r in cells if r["policy"] == pol], key=lambda x: int(x["seed"]))
        xs = [int(r["e5_capped_duplicate_queries"]) / 100.0 for r in selected]
        col = C_BRICK if "B_" in pol or pol == "DENSE_STATIC" else C_NAVY
        b.scatter(xs, i + np.linspace(-0.13, 0.13, 6), s=15, color=col, alpha=0.80,
                  label="Six sampling seeds (41–46)" if i == 1 else None, zorder=3)
        match = next((r for r in expected if r["policy"] == pol), None)
        if match:
            b.scatter([100.0 * float(match["mean_exact_collision_probability"])], [i], marker="D", s=32,
                      facecolors="white", edgecolors=C_CHARCOAL, lw=1.05,
                      label="Finite-pool expectation" if i == 1 else None, zorder=4)
    b.set_yticks(range(6), labels)
    b.invert_yaxis()
    b.set_xlim(-0.25, 10.1)
    b.set_xlabel("Queries with ≥1 Repeated Input (%)")
    b.set_title("(b) Within-List Input Repetition", loc="left", fontsize=9.2, fontweight="bold", pad=8)
    b.grid(axis="x", zorder=0)
    b.set_axisbelow(True)
    b.tick_params(axis="y", length=0)
    b.legend(loc="center right", bbox_to_anchor=(1.0, 0.43), fontsize=7.4, frameon=False)

    # Panel C: Low dosage of list-level repair
    for i, pol in enumerate(["R_UNIQUE", "B_UNIQUE"]):
        row = next(r for r in summary if r["policy"] == pol)
        total_slots = int(row["changed_slots_total"])
        query_total = sum(int(r["changed_queries"]) for r in cells if r["policy"] == pol)
        q_rate = 100.0 * query_total / 60000.0
        s_rate = 100.0 * total_slots / 240000.0
        c.barh(i - 0.18, q_rate, height=0.30, color=C_NAVY, edgecolor=C_CHARCOAL, lw=0.65,
               label="Query-seed lists (n = 60,000)" if i == 0 else None)
        c.barh(i + 0.18, s_rate, height=0.30, color="#F3DDD9", edgecolor=C_BRICK, hatch="///", lw=0.7,
               label="Negative slots (n = 240,000)" if i == 0 else None)
        c.text(q_rate + 0.16, i - 0.18, f"{q_rate:.4f}%" if q_rate < 0.1 else f"{q_rate:.3f}%", va="center", fontsize=8.0)
        c.text(s_rate + 0.16, i + 0.18, f"{s_rate:.4f}%" if s_rate < 0.1 else f"{s_rate:.3f}%", va="center", fontsize=8.0)
    c.set_yticks([0, 1], ["Random-Unique", "BM25-Unique"])
    c.invert_yaxis()
    c.set_xlim(0, 10.8)
    c.set_xlabel("Fraction Modified by Repair (%)")
    c.set_title("(c) Low Dosage of List-Level Repair", loc="left", fontsize=9.2, fontweight="bold", pad=8)
    c.grid(axis="x", zorder=0)
    c.set_axisbelow(True)
    c.tick_params(axis="y", length=0)
    c.legend(loc="upper right", fontsize=7.4, frameon=False)

    # Panel D: ECDF of cosine shifts in replacement slots
    for pol, col, ls, lbl in [
        ("B_UNIQUE", C_BRICK, "-", "BM25-Unique (4,820 slots)"),
        ("R_UNIQUE", C_NAVY, "--", "Random-Unique (10 slots)"),
    ]:
        x = np.sort([float(r["delta_fixed_e5_cosine"]) for r in repairs if r["policy"] == pol])
        y = np.arange(1, len(x) + 1) / len(x)
        d.step(x, y, where="post", color=col, linestyle=ls, lw=1.35, label=lbl)
    d.axvline(0.0, color=C_GRAY, ls=":", lw=0.85)
    d.set_xlim(-0.125, 0.125)
    d.set_ylim(0.0, 1.03)
    d.set_xlabel("Change in Pretrained-E5 Cosine (New − Old)")
    d.set_ylabel("Empirical CDF")
    d.set_title("(d) Difficulty Shifts in Replaced Slots", loc="left", fontsize=9.2, fontweight="bold", pad=8)
    d.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    d.grid(axis="both", zorder=0)
    d.set_axisbelow(True)

    save_fig(fig, "fig03_duplication_mechanism")


# ===========================================================================
# FIGURE 4 (Main Body, FLAGSHIP): Dual-Encoder (E5 & BGE) x 3 Objectives x 4 Benchmarks
# ===========================================================================
def make_fig04() -> None:
    ds_specs = [
        ("toucan_mcp_pooled", "recall@5", 100.0, "Toucan MCP (R@5 %)\nUnseen, 2,043 tools", (22.5, 60.5)),
        ("livemcpbench_pooled", "recall@5", 100.0, "LiveMCPBench (R@5 %)\nUnseen, 525 tools", (11.5, 53.5)),
        ("legacy_observed_test", "recall@5", 100.0, "ToolRet Pooled (R@5 %)\nHist., 44,453 tools", (20.5, 43.5)),
        ("bfcl_live_multiple", "mrr", 1.0, "BFCL Live (MRR)\nMenus, 2–37 tools", (0.865, 0.972)),
    ]
    # Pretrained / Qwen3 baselines per (dataset, family)
    ref_lines = {
        ("toucan_mcp_pooled", "e5"): (get_mcp_base("toucan_mcp_pooled", "baseline_e5_pretrained", "recall@5") * 100,
                                      get_mcp_base("toucan_mcp_pooled", "baseline_qwen3_0p6b_pretrained", "recall@5") * 100),
        ("toucan_mcp_pooled", "bge"): (get_mcp_base("toucan_mcp_pooled", "baseline_bge_pretrained", "recall@5") * 100,
                                       get_mcp_base("toucan_mcp_pooled", "baseline_qwen3_0p6b_pretrained", "recall@5") * 100),
        ("livemcpbench_pooled", "e5"): (get_mcp_base("livemcpbench_pooled", "baseline_e5_pretrained", "recall@5") * 100,
                                        get_mcp_base("livemcpbench_pooled", "baseline_qwen3_0p6b_pretrained", "recall@5") * 100),
        ("livemcpbench_pooled", "bge"): (get_mcp_base("livemcpbench_pooled", "baseline_bge_pretrained", "recall@5") * 100,
                                         get_mcp_base("livemcpbench_pooled", "baseline_qwen3_0p6b_pretrained", "recall@5") * 100),
        ("legacy_observed_test", "e5"): (29.65, 40.50),
        ("legacy_observed_test", "bge"): (31.19, 40.50),
        ("bfcl_live_multiple", "e5"): (0.9340, 0.9597),
        ("bfcl_live_multiple", "bge"): (0.9463, 0.9597),
    }

    objs = [
        "explicit_1p4",
        "explicit_1p4_plus_inbatch_positives",
        "explicit_1p4_plus_random_matched",
    ]
    xs = np.array([0.0, 1.0, 2.0])
    xt_labels = [r"$L_0$", r"$L_+$", r"$L_{\mathrm{rand}}$"]

    fig, axes = plt.subplots(2, 4, figsize=(6.5, 4.45), sharex=True)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.82, bottom=0.11, hspace=0.20, wspace=0.34)

    row_titles = [("e5", "E5-small-v2 (33M)"), ("bge", "BGE-small-en-v1.5 (33M)")]

    for r_idx, (fam, fam_label) in enumerate(row_titles):
        for c_idx, (ds, met, scale, col_title, ylim) in enumerate(ds_specs):
            ax = axes[r_idx, c_idx]
            pre_val, qwen_val = ref_lines[(ds, fam)]

            ax.axhline(pre_val, color=C_GRAY, ls=":", lw=0.9, zorder=1)
            ax.axhline(qwen_val, color="#999999", ls="-.", lw=0.8, zorder=1)

            for pol, col, ls, mk, mfc, lbl in [
                ("R_ID", C_NAVY, "-", "o", C_NAVY, "Random ($R_{\\mathrm{ID}}$)"),
                ("B_ID", C_BRICK, "--", "s", "white", "BM25 ($B_{\\mathrm{ID}}$)"),
            ]:
                rows = [get_cell(ds, fam, pol, o, met) for o in objs]
                means = np.array([float(x["mean"]) * scale for x in rows])
                sds = np.array([float(x["seed_sd"]) * scale for x in rows])
                for s in [42, 43, 44, 45, 46]:
                    svals = [float(x[f"seed_{s}"]) * scale for x in rows]
                    ax.plot(xs, svals, color=col, alpha=0.22, lw=0.65, ls=ls, zorder=2)
                ax.errorbar(xs, means, yerr=sds, fmt=mk, color=col, mfc=mfc, mec=col,
                            ls=ls, lw=1.35, ms=4.3, capsize=2.4, elinewidth=0.95, zorder=4,
                            label=lbl if (r_idx == 0 and c_idx == 0) else None)

            # Place BM25 numeric annotations strictly below each lower error bar
            b_rows = [get_cell(ds, fam, "B_ID", o, met) for o in objs]
            b_means = [float(x["mean"]) * scale for x in b_rows]
            b_sds = [float(x["seed_sd"]) * scale for x in b_rows]
            yr = ylim[1] - ylim[0]
            for xi, (bm, bs) in enumerate(zip(b_means, b_sds)):
                if scale == 100.0:
                    y_txt = bm - bs - 0.032 * yr
                    ax.text(xi, y_txt, f"{bm:.1f}", ha="center", va="top", fontsize=6.9, color=C_BRICK,
                            bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.75))
                elif xi in (0, 2):
                    y_txt = bm - bs - 0.035 * yr
                    ax.text(xi, y_txt, f"{bm:.3f}", ha="center", va="top", fontsize=6.7, color=C_BRICK,
                            bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.75))

            ax.set_ylim(ylim)
            ax.set_xlim(-0.38, 2.38)
            ax.set_xticks(xs, xt_labels)
            ax.grid(axis="y", zorder=0)
            ax.set_axisbelow(True)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=8.1, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(f"{fam_label}\nScore", fontsize=8.2, fontweight="bold")
            if c_idx == 3:
                ax.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96])

    handles = [
        Line2D([], [], color=C_NAVY, marker="o", mfc=C_NAVY, ms=4.5, ls="-", lw=1.35, label="Random ($R_{\\mathrm{ID}}$) mean ± SD"),
        Line2D([], [], color=C_BRICK, marker="s", mfc="white", mec=C_BRICK, ms=4.5, ls="--", lw=1.35, label="BM25 ($B_{\\mathrm{ID}}$) mean ± SD"),
        Line2D([], [], color=C_GRAY, ls=":", lw=1.0, label="Untuned E5 / BGE"),
        Line2D([], [], color="#999999", ls="-.", lw=0.9, label="Untuned Qwen3-0.6B"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.985),
               ncol=4, frameon=False, fontsize=7.6, handlelength=2.1, columnspacing=1.1)

    save_fig(fig, "fig04_dual_encoder_main")


# ===========================================================================
# FIGURE 5 (Main Body): Mechanistic Disentanglement & Dual-CI Forest Plot
# ===========================================================================
def make_fig05() -> None:
    fig = plt.figure(figsize=(6.5, 4.95))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.05, 1.05], hspace=0.34, wspace=0.22)

    large_rows = [
        ("toucan_mcp_pooled", "e5", "Toucan MCP · E5"),
        ("toucan_mcp_pooled", "bge", "Toucan MCP · BGE"),
        ("livemcpbench_pooled", "e5", "LiveMCPBench · E5"),
        ("livemcpbench_pooled", "bge", "LiveMCPBench · BGE"),
        ("legacy_observed_test", "e5", "ToolRet · E5"),
        ("legacy_observed_test", "bge", "ToolRet · BGE"),
    ]
    bfcl_rows = [
        ("bfcl_live_multiple", "e5", "BFCL Live · E5"),
        ("bfcl_live_multiple", "bge", "BFCL Live · BGE"),
    ]

    contrast_sets = [
        [
            ("B__Lplus_minus_L0", C_NAVY, "D", +0.23, r"$L_+ - L_0$"),
            ("B__Lrand_minus_L0", C_TEAL, "^", 0.00, r"$L_{\mathrm{rand}} - L_0$"),
            ("B__Lplus_minus_Lrand", C_CHARCOAL, "s", -0.23, r"$L_+ - L_{\mathrm{rand}}$"),
        ],
        [
            ("interaction__Lplus_vs_L0", C_NAVY, "D", +0.23, r"$L_+$ vs. $L_0$"),
            ("interaction__Lrand_vs_L0", C_TEAL, "^", 0.00, r"$L_{\mathrm{rand}}$ vs. $L_0$"),
            ("interaction__Lplus_vs_Lrand", C_CHARCOAL, "s", -0.23, r"$L_+$ vs. $L_{\mathrm{rand}}$"),
        ],
    ]

    def draw_forest(ax, row_list, cset, metric, scale, xlim, xticks, show_ylabels=True):
        ys = np.arange(len(row_list))[::-1]
        for idx, (ds, fam, label) in enumerate(row_list):
            y0 = ys[idx]
            if idx > 0 and idx % 2 == 0:
                ax.axhline(y0 + 0.5, color="#DDDDDD", lw=0.75, zorder=0)
            for cname, col, mk, dy, _ in cset:
                r = get_contrast(ds, fam, cname, metric)
                m = float(r["mean"]) * scale
                glo, ghi = float(r["group_ci_low"]) * scale, float(r["group_ci_high"]) * scale
                tlo, thi = float(r["seed_t_ci_low"]) * scale, float(r["seed_t_ci_high"]) * scale
                yy = y0 + dy
                # Thin outer 5-seed Student-t CI
                ax.plot([tlo, thi], [yy, yy], color=col, lw=0.85, alpha=0.70, zorder=2)
                ax.plot([tlo, tlo], [yy - 0.055, yy + 0.055], color=col, lw=0.8, alpha=0.75, zorder=2)
                ax.plot([thi, thi], [yy - 0.055, yy + 0.055], color=col, lw=0.8, alpha=0.75, zorder=2)
                # Thick inner dependency-group bootstrap CI
                ax.plot([glo, ghi], [yy, yy], color=col, lw=2.3, solid_capstyle="butt", zorder=3)
                # Marker
                mfc = "white" if "Lrand" in cname and "Lplus" in cname else col
                ax.scatter([m], [yy], marker=mk, s=22, color=col, facecolor=mfc, edgecolor=col, lw=0.9, zorder=4)
        ax.axvline(0.0, color=C_GRAY, ls="--", lw=0.85, zorder=1)
        ax.set_yticks(ys, [x[2] for x in row_list] if show_ylabels else [""] * len(row_list))
        ax.set_ylim(-0.52, len(row_list) - 0.48)
        ax.set_xlim(xlim)
        ax.set_xticks(xticks)
        ax.grid(axis="x", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)

    # Top row: Large catalogs (Recall@5 pp)
    ax00 = fig.add_subplot(gs[0, 0])
    ax01 = fig.add_subplot(gs[0, 1])
    draw_forest(ax00, large_rows, contrast_sets[0], "recall@5", 100.0, (-6.0, 19.0), [-5, 0, 5, 10, 15], True)
    draw_forest(ax01, large_rows, contrast_sets[1], "recall@5", 100.0, (-6.0, 19.0), [-5, 0, 5, 10, 15], False)
    ax00.set_title("(a) Direct BM25 Recovery (Recall@5 pp)", loc="left", fontsize=9.0, fontweight="bold", pad=6)
    ax01.set_title("(b) Source × Objective Interaction (Recall@5 pp)", loc="left", fontsize=9.0, fontweight="bold", pad=6)

    # Bottom row: BFCL Live (MRR)
    ax10 = fig.add_subplot(gs[1, 0])
    ax11 = fig.add_subplot(gs[1, 1])
    draw_forest(ax10, bfcl_rows, contrast_sets[0], "mrr", 1.0, (-0.025, 0.052), [-0.02, 0.00, 0.02, 0.04], True)
    draw_forest(ax11, bfcl_rows, contrast_sets[1], "mrr", 1.0, (-0.025, 0.052), [-0.02, 0.00, 0.02, 0.04], False)
    ax10.set_xlabel("Direct BM25 Gain (ΔMRR on BFCL Live)", fontsize=8.3)
    ax11.set_xlabel(r"Interaction $\Delta_{\mathrm{int}}$ (ΔMRR on BFCL Live)", fontsize=8.3)

    # Unified top legend
    handles = [
        Line2D([], [], color=C_NAVY, marker="D", ms=4.5, lw=2.3, label=r"$L_+$ vs. $L_0$"),
        Line2D([], [], color=C_TEAL, marker="^", ms=4.8, lw=2.3, label=r"$L_{\mathrm{rand}}$ vs. $L_0$"),
        Line2D([], [], color=C_CHARCOAL, marker="s", mfc="white", ms=4.5, lw=2.3, label=r"$L_+$ vs. $L_{\mathrm{rand}}$"),
        Line2D([], [], color=C_GRAY, lw=2.4, label="Thick: 95% group CI"),
        Line2D([], [], color=C_GRAY, lw=0.85, marker="|", ms=6, label="Thin: 5-seed $t$-CI"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.99),
               ncol=5, frameon=False, fontsize=7.3, handlelength=1.8, columnspacing=0.85)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.88, bottom=0.10)
    save_fig(fig, "fig05_mechanism_contrasts")


# ===========================================================================
# FIGURE A1 (Appendix): Selected-Pipeline BFCL Contrasts + E5 Seed Decomposition
# ===========================================================================
def make_figA1() -> None:
    contrasts = dsm["figures"]["fig2_primary_conditional_intervals"]["contrasts"]
    decomp = next(
        x for x in read_csv(RES_DIR / "same_seed_recipe_and_seed_composition_decomposition.csv")
        if x["dataset"] == "bfcl_live_multiple" and x["contrast"] == "B_UNIQUE_minus_B_ID"
    )
    eff = [
        x for x in read_csv(RES_DIR / "fixed_vs_selected_recipe_effects.csv")
        if x["dataset"] == "bfcl_live_multiple" and x["contrast"] == "B_UNIQUE_minus_B_ID"
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.15), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(left=0.25, right=0.98, top=0.81, bottom=0.19, wspace=0.64)

    # Panel (a): 4 locked primary contrasts on BFCL live
    ylabs = [
        "E5: BM25-Unique − Random",
        "E5: BM25-Unique − BM25",
        "BGE: BM25-Unique − Random",
        "BGE: BM25-Unique − BM25",
    ]
    ys = [3, 2, 1, 0]
    for y, c in zip(ys, contrasts):
        m = c["mean"]
        glo, ghi = c["group_ci"]
        qlo, qhi = c["query_ci"]
        ax1.errorbar(m, y - 0.12, xerr=[[m - glo], [ghi - m]], fmt="D", ms=4.2,
                     color=C_NAVY, mfc=C_NAVY, lw=1.25, capsize=2.5, zorder=3)
        ax1.errorbar(m, y + 0.12, xerr=[[m - qlo], [qhi - m]], fmt="o", ms=4.0,
                     color=C_GRAY, mfc="white", lw=0.85, capsize=2.2, zorder=3)
        ax1.text(0.0225, y, fmt_signed(m, 4), va="center", ha="left", fontsize=7.5)
    ax1.axvline(0.0, color=C_CHARCOAL, ls="--", lw=0.85)
    ax1.axvline(0.005, color=C_BRICK, ls=":", lw=0.9)
    ax1.set_yticks(ys, ylabs)
    ax1.set_ylim(-0.55, 3.55)
    ax1.set_xlim(-0.054, 0.022)
    ax1.set_xticks([-0.05, -0.03, -0.01, 0.01])
    ax1.set_xlabel("BFCL Live ΔMRR (Selected Pipelines)")
    ax1.set_title("(a) Locked 5-Seed Primary Contrasts", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    ax1.grid(axis="x", zorder=0)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", length=0)

    # Panel (b): E5 BM25-Unique - BM25 per-seed effects
    all5 = np.array(json.loads(next(x["per_seed_deltas"] for x in eff if x["design"] == "selected_recipe_all5seeds")))
    ax2.scatter(range(42, 47), all5, c=[C_GRAY, C_GRAY, C_GRAY, C_BRICK, C_BRICK], s=32, zorder=3)
    ax2.axhline(0.0, color=C_GRAY, lw=0.8, ls="--")
    mean5 = float(decomp["selected_all5_primary"])
    mean3 = float(decomp["selected_same3"])
    ax2.axhline(mean5, color=C_NAVY, ls=":", lw=1.0, label=f"All 5 seeds ({fmt_signed(mean5, 4)})")
    ax2.axhline(mean3, color=C_BRICK, ls="-.", lw=0.95, label=f"Seeds 42–44 ({fmt_signed(mean3, 4)})")
    ax2.set_xticks(range(42, 47))
    ax2.set_xlabel("Predetermined Seed")
    ax2.set_ylabel("Per-Seed ΔMRR")
    ax2.set_ylim(-0.030, 0.068)
    ax2.set_title("(b) E5 BM25-Unique − BM25 Seeds", loc="left", fontsize=8.8, fontweight="bold", pad=6)
    ax2.legend(frameon=False, fontsize=7.3, loc="upper left")
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)

    handles = [
        Line2D([], [], color=C_NAVY, marker="D", ms=4.2, lw=1.25, label="Primary 95% group CI (220 groups)"),
        Line2D([], [], color=C_GRAY, marker="o", mfc="white", ms=4.0, lw=0.85, label="Sensitivity 95% query CI"),
        Line2D([], [], color=C_BRICK, ls=":", lw=0.95, label="+0.005 practical margin"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 0.99), ncol=3, frameon=False, fontsize=7.4)
    save_fig(fig, "figA1_selected_bfcl_decomp")


# ===========================================================================
# FIGURE A2 (Appendix): Development-Grid Trajectories (36 trajectories, 3x3)
# ===========================================================================
def make_figA2() -> None:
    g = read_csv(RES_DIR / "development_grid108.csv")
    pols = [
        ("e5", "R_ID", "E5: Random"),
        ("e5", "B_ID", "E5: BM25"),
        ("e5", "B_UNIQUE", "E5: BM25-Unique"),
        ("e5", "R_UNIQUE", "E5: Random-Unique"),
        ("e5", "MIXED_2R2B", "E5: Mixed (2R+2B)"),
        ("e5", "DENSE_STATIC", "E5: Dense-Static"),
        ("bge", "R_ID", "BGE: Random"),
        ("bge", "B_ID", "BGE: BM25"),
        ("bge", "B_UNIQUE", "BGE: BM25-Unique"),
    ]
    styles = [
        ("1e-05", "0.01", "#888888", "--", "o", r"lr = $10^{-5}$, $\tau$ = 0.01"),
        ("1e-05", "0.05", C_NAVY, "--", "s", r"lr = $10^{-5}$, $\tau$ = 0.05"),
        ("2e-05", "0.01", "#888888", "-", "o", r"lr = $2\times 10^{-5}$, $\tau$ = 0.01"),
        ("2e-05", "0.05", C_BRICK, "-", "s", r"lr = $2\times 10^{-5}$, $\tau$ = 0.05"),
    ]
    fig, axs = plt.subplots(3, 3, figsize=(6.5, 5.05), sharex=True, sharey=True)
    for ax, (fam, pol, title) in zip(axs.flat, pols):
        for lr, temp, col, ls, mark, lbl in styles:
            r = sorted(
                [x for x in g if x["family"] == fam and x["policy"] == pol and x["lr"] == lr and x["temperature"] == temp],
                key=lambda x: int(x["steps"])
            )
            ax.plot([int(x["steps"]) for x in r], [100.0 * float(x["recall@5"]) for x in r],
                    color=col, ls=ls, marker=mark, ms=3.1, lw=1.05, label=lbl)
        ax.set_title(title, fontsize=8.6, loc="left", fontweight="bold")
        ax.set_xticks([312, 625, 1250])
        ax.set_ylim(22, 55)
        ax.grid(axis="y", color="#E5E5E5", lw=0.5)
    for ax in axs[:, 0]:
        ax.set_ylabel("Dev Recall@5 (%)")
    for ax in axs[-1, :]:
        ax.set_xlabel("Optimizer Updates")
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.52, 0.995), frameon=False, fontsize=7.4)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.90, bottom=0.10, hspace=0.32, wspace=0.13)
    save_fig(fig, "figA2_dev_trajectories")


# ===========================================================================
# FIGURE A3 (Appendix): Complete 7-Benchmark Cross-Task Performance & Rank Heatmap
# ===========================================================================
def make_figA3() -> None:
    rr_old = read_csv(RES_DIR / "cross_dataset_rankings50.csv")
    old_idx = {(r["dataset"], r["method"]): float(r["mean"]) for r in rr_old}

    datasets = [
        ("toucan_mcp_pooled", "recall@5", True, "Toucan MCP\nR@5 (%)\nn=1,799"),
        ("livemcpbench_pooled", "recall@5", True, "LiveMCP\nR@5 (%)\nn=67"),
        ("legacy_observed_test", "recall@5", True, "ToolRet\nR@5 (%)\nn=7,961"),
        ("bfcl_live_multiple", "mrr", False, "BFCL Live\nMRR\nn=1,050"),
        ("bfcl_multiple", "mrr", False, "BFCL Mult.\nMRR\nn=199"),
        ("bfcl_parallel_multiple", "mrr", False, "BFCL Par.\nMRR\nn=22"),
        ("toolhop", "recall@5", True, "ToolHop\nRef. R@5 (%)\nn=994"),
    ]

    # 16 rows: 4 references + 12 factorial conditions (625 updates, 5-seed means)
    row_defs = [
        ("Qwen3-0.6B (untuned)", "ref", ("baseline_qwen3_0p6b_pretrained", "baseline_qwen_reference")),
        (r"BGE Random ($L_+$)", "cell", ("bge", "R_ID", "explicit_1p4_plus_inbatch_positives")),
        (r"BGE Random ($L_{\mathrm{rand}}$)", "cell", ("bge", "R_ID", "explicit_1p4_plus_random_matched")),
        (r"BGE Random ($L_0$)", "cell", ("bge", "R_ID", "explicit_1p4")),
        (r"E5 Random ($L_+$)", "cell", ("e5", "R_ID", "explicit_1p4_plus_inbatch_positives")),
        (r"E5 Random ($L_{\mathrm{rand}}$)", "cell", ("e5", "R_ID", "explicit_1p4_plus_random_matched")),
        (r"E5 Random ($L_0$)", "cell", ("e5", "R_ID", "explicit_1p4")),
        (r"BGE BM25 ($L_+$)", "cell", ("bge", "B_ID", "explicit_1p4_plus_inbatch_positives")),
        (r"BGE BM25 ($L_{\mathrm{rand}}$)", "cell", ("bge", "B_ID", "explicit_1p4_plus_random_matched")),
        (r"E5 BM25 ($L_+$)", "cell", ("e5", "B_ID", "explicit_1p4_plus_inbatch_positives")),
        (r"E5 BM25 ($L_{\mathrm{rand}}$)", "cell", ("e5", "B_ID", "explicit_1p4_plus_random_matched")),
        ("Pretrained BGE", "ref", ("baseline_bge_pretrained", "baseline_bge")),
        ("Pretrained E5", "ref", ("baseline_e5_pretrained", "baseline_e5")),
        ("BM25 Retrieval", "ref", ("baseline_bm25", "baseline_bm25")),
        (r"BGE BM25 ($L_0$)", "cell", ("bge", "B_ID", "explicit_1p4")),
        (r"E5 BM25 ($L_0$)", "cell", ("e5", "B_ID", "explicit_1p4")),
    ]

    vals = np.zeros((len(row_defs), len(datasets)))
    for i, (_, kind, spec) in enumerate(row_defs):
        for j, (ds, met, _, _) in enumerate(datasets):
            if kind == "cell":
                fam, pol, obj = spec
                vals[i, j] = float(get_cell(ds, fam, pol, obj, met)["mean"])
            else:
                mcp_id, old_id = spec
                if ds in ("toucan_mcp_pooled", "livemcpbench_pooled"):
                    vals[i, j] = get_mcp_base(ds, mcp_id, met)
                else:
                    vals[i, j] = old_idx[(ds, old_id)]

    # Compute column-wise average ranks (1 = best)
    ranks = np.zeros_like(vals)
    for j in range(len(datasets)):
        col = vals[:, j]
        # rank descending with average ties
        for i in range(len(col)):
            higher = np.sum(col > col[i] + 1e-12)
            ties = np.sum(np.abs(col - col[i]) <= 1e-12)
            ranks[i, j] = higher + 1.0 + (ties - 1.0) / 2.0

    fig, ax = plt.subplots(figsize=(6.5, 5.25))
    im = ax.imshow(ranks, cmap="YlGnBu_r", vmin=1, vmax=16, aspect="auto")
    for i in range(len(row_defs)):
        for j, (_, _, is_pct, _) in enumerate(datasets):
            txt = f"{vals[i, j] * 100:.1f}" if is_pct else f"{vals[i, j]:.3f}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if ranks[i, j] <= 8.0 else "#111111", fontsize=7.6)

    ax.set_yticks(range(len(row_defs)), [r[0] for r in row_defs])
    ax.set_xticks(range(len(datasets)), [d[3] for d in datasets])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=5, labelsize=7.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.026)
    cbar.set_label("Within-Benchmark Rank (1 = Best)", fontsize=8.2)
    cbar.set_ticks([1, 4, 8, 12, 16])
    fig.subplots_adjust(left=0.25, right=0.90, top=0.84, bottom=0.03)
    save_fig(fig, "figA3_cross_task_heatmap")


# ===========================================================================
# FIGURE A4 (Appendix): Quality vs Single-Query Synchronous Inference Latency
# ===========================================================================
def make_figA4() -> None:
    vals = dsm["figures"]["fig3_quality_latency_reference"]["values"]
    label_map = {
        "S3_e5_R_ID_s42": "E5: Random",
        "S3_e5_B_ID_s42": "E5: BM25",
        "S3_e5_SELECTED_EXTENSION_s42": "E5: BM25-Unique",
        "S5_bge_R_ID_s42": "BGE: Random",
        "S5_bge_B_ID_s42": "BGE: BM25",
        "S5_bge_SELECTED_EXTENSION_s42": "BGE: BM25-Unique",
        "baseline_bm25": "BM25 Retrieval",
        "baseline_e5": "Pretrained E5",
        "baseline_bge": "Pretrained BGE",
        "baseline_qwen_reference": "Qwen3-0.6B (untuned)",
    }
    order = list(label_map.keys())
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 3.85), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0, 1.15, 1.0]})
    fig.subplots_adjust(left=0.25, right=0.98, top=0.83, bottom=0.14, wspace=0.32)
    ys = np.arange(10)[::-1]

    for j, ds in enumerate(["legacy_observed_test", "bfcl_live_multiple"]):
        by_id = {x["run_id"]: x for x in vals if x["dataset"] == ds}
        qa, ta = axes[2 * j], axes[2 * j + 1]
        for yy, rid in zip(ys, order):
            x = by_id[rid]
            v = x["quality"]
            is_base = rid.startswith("baseline")
            col = C_GRAY if is_base else (C_NAVY if "R_ID" in rid else C_BRICK)
            mark = "s" if is_base else "o"
            scale = 100.0 if j == 0 else 1.0
            qa.errorbar(v["mean"] * scale, yy, xerr=(v["sample_sd"] or 0.0) * scale,
                        fmt=mark, color=col, ms=3.8, lw=0.95, capsize=2.2)
            m = x["latency_median_ms"]
            lo, hi = x["round_median_range_ms"]
            ta.errorbar(m, yy, xerr=[[m - lo], [hi - m]], fmt=mark, color=col, ms=3.8, lw=0.95, capsize=2.2)
        qa.set_title("ToolRet Pooled\nRecall@5 (%)" if j == 0 else "BFCL Live\nMRR (0–1)", fontsize=8.6, pad=8, fontweight="bold")
        ta.set_title("Pooled Latency\nMedian (ms)" if j == 0 else "BFCL Latency\nMedian (ms)", fontsize=8.6, pad=8, fontweight="bold")
        ta.set_xscale("log")
        ta.xaxis.set_minor_formatter(mticker.NullFormatter())
        ta.xaxis.set_minor_locator(mticker.NullLocator())
        if j == 0:
            qa.set_xlim(23, 44)
            qa.set_xticks([25, 35, 45])
            ta.set_xlim(1.6, 48)
            ta.set_xticks([2, 10, 40])
            ta.set_xticklabels(["2", "10", "40"])
        else:
            qa.set_xlim(0.85, 0.98)
            qa.set_xticks([0.85, 0.90, 0.95])
            ta.set_xlim(0.045, 48)
            ta.set_xticks([0.1, 1, 10])
            ta.set_xticklabels(["0.1", "1", "10"])
        for ax in (qa, ta):
            ax.axhline(3.5, color="#AAAAAA", lw=0.7)
            ax.set_ylim(-0.6, 9.6)
            ax.grid(axis="x", zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(ys, [label_map[k] for k in order])
    save_fig(fig, "figA4_quality_latency")


if __name__ == "__main__":
    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_figA1()
    make_figA2()
    make_figA3()
    make_figA4()
    print("Generated all 9 TMLR figures in:", OUT_DIR)
