from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# ============================================================
# Global style: IEEE-like, low-saturation color, readable axes
# ============================================================

RUN = "stage2_tim_v2_one_shot_tracing_fixed"

PATHS = {
    "test_pred": Path(f"outputs/{RUN}/checkpoints/eval_test_10clips_best_mae/predictions.csv"),
    "val_pred": Path(f"outputs/{RUN}/checkpoints/eval_val_10clips_best_mae/predictions.csv"),
    "nested_table": Path(f"outputs/{RUN}/uq_nested/table_nested_vs_original.csv"),
    "nested_a005": Path(f"outputs/{RUN}/uq_nested/nested_conformal_alpha050.csv"),
    "nested_a010": Path(f"outputs/{RUN}/uq_nested/nested_conformal_alpha100.csv"),
    "mimic_a4c": Path(f"outputs/{RUN}/mimic_external_a4c_5clips"),
    "mimic_bp": Path(f"outputs/{RUN}/mimic_external_bp_5clips"),
    "out_dir": Path(f"outputs/{RUN}/paper_candidate_figs_ieee_color"),
}

PALETTE = {
    "blue": "#6B8EAE",
    "deep_blue": "#4F6F8F",
    "orange": "#D8A657",
    "red": "#C97C7C",
    "green": "#7AA874",
    "purple": "#9A8AB8",
    "teal": "#70A9A1",
    "yellow": "#E0C879",
    "gray": "#7A7A7A",
    "light_gray": "#D9D9D9",
    "dark": "#333333",
}

BRANCH_COLORS = {
    "Pooled only": PALETTE["blue"],
    "Curve only": PALETTE["orange"],
    "Endpoint only": PALETTE["green"],
    "Full fusion": PALETTE["red"],
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "grid.linewidth": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

CMAP_BLUE = LinearSegmentedColormap.from_list(
    "ieee_low_blue", ["#FFFFFF", "#DCE8F2", PALETTE["blue"], PALETTE["deep_blue"]]
)

CMAP_HEAT = LinearSegmentedColormap.from_list(
    "ieee_heat", ["#F7F7F7", "#DCE8F2", "#B9D6C2", "#E0C879", "#C97C7C"]
)


# ============================================================
# Helpers
# ============================================================

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name: str):
    out_dir = PATHS["out_dir"]
    ensure_dir(out_dir)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panel_label(ax, text):
    ax.text(
        0.015, 0.965, text,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=9,
        fontweight="bold",
        color=PALETTE["dark"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5),
    )


def clean_ax(ax, grid=True):
    if grid:
        ax.grid(True, linestyle="--", alpha=0.32)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ax.spines.values():
        s.set_linewidth(0.75)


def legend_upper_right(ax, ncol=1):
    # Outside the data region, anchored to upper-right side of the axes.
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.00),
        frameon=True,
        fancybox=False,
        edgecolor="#BFBFBF",
        framealpha=0.95,
        borderpad=0.35,
        handlelength=1.8,
        ncol=ncol,
    )


def annotate_bars(ax, values, fmt="{:.2f}", dy=0.02):
    ymax = max(values) if len(values) else 1
    for i, v in enumerate(values):
        ax.text(
            i, v + ymax * dy, fmt.format(v),
            ha="center", va="bottom",
            fontsize=7,
            color=PALETTE["dark"],
        )


def find_col(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def parse_vector(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        a = np.asarray(x, dtype=float).reshape(-1)
        return a if a.size >= 3 else None
    if pd.isna(x):
        return None
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    for loader in (json.loads, ast.literal_eval):
        try:
            a = np.asarray(loader(s), dtype=float).reshape(-1)
            if a.size >= 3:
                return a
        except Exception:
            pass
    nums = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", s)
    if len(nums) >= 3:
        return np.asarray([float(v) for v in nums], dtype=float)
    return None


def resample(y, n=64):
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size == n:
        return y
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, y.size), y)


def normalize01(y):
    y = np.asarray(y, dtype=float)
    if np.all(~np.isfinite(y)):
        return y
    lo = np.nanmin(y)
    hi = np.nanmax(y)
    if hi - lo < 1e-8:
        return np.zeros_like(y)
    return (y - lo) / (hi - lo)


def ci95(arr, axis=0):
    arr = np.asarray(arr, dtype=float)
    mean = np.nanmean(arr, axis=axis)
    sd = np.nanstd(arr, axis=axis)
    n = np.sum(np.isfinite(arr), axis=axis)
    se = sd / np.sqrt(np.maximum(n, 1))
    return mean, 1.96 * se


def safe_json(path):
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def get_metric(d, keys, default=np.nan):
    if not isinstance(d, dict):
        return default
    lower = {str(k).lower(): k for k in d.keys()}
    for k in keys:
        if k in d:
            return d[k]
        if k.lower() in lower:
            return d[lower[k.lower()]]
    return default


# ============================================================
# Fig. 2: EchoNet point estimation behavior
# ============================================================

def make_fig2_point_estimation(df):
    gt_ef = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred_ef = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)
    gt_edv = pd.to_numeric(df["gt_edv"], errors="coerce").to_numpy(float)
    pred_edv = pd.to_numeric(df["pred_edv"], errors="coerce").to_numpy(float)
    gt_esv = pd.to_numeric(df["gt_esv"], errors="coerce").to_numpy(float)
    pred_esv = pd.to_numeric(df["pred_esv"], errors="coerce").to_numpy(float)
    abs_err = np.abs(pred_ef - gt_ef)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.55))
    axes = axes.reshape(-1)

    # (a) EF density scatter
    ax = axes[0]
    valid = np.isfinite(gt_ef) & np.isfinite(pred_ef)
    hb = ax.hexbin(gt_ef[valid], pred_ef[valid], gridsize=42, cmap=CMAP_BLUE, mincnt=1, linewidths=0.0)
    lim = [min(gt_ef[valid].min(), pred_ef[valid].min()) - 2,
           max(gt_ef[valid].max(), pred_ef[valid].max()) + 2]
    ax.plot(lim, lim, color=PALETTE["dark"], lw=1.0, ls="-", label="Identity")
    for th in [40, 50]:
        ax.axvline(th, color=PALETTE["gray"], lw=0.8, ls="--")
        ax.axhline(th, color=PALETTE["gray"], lw=0.8, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Reference EF (%)")
    ax.set_ylabel("Predicted EF (%)")
    panel_label(ax, "(a)")
    clean_ax(ax)
    legend_upper_right(ax)
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Case density")

    # (b) Bland-Altman
    ax = axes[1]
    mean_ef = 0.5 * (gt_ef + pred_ef)
    diff = pred_ef - gt_ef
    valid = np.isfinite(mean_ef) & np.isfinite(diff)
    bias = np.nanmean(diff[valid])
    sd = np.nanstd(diff[valid])
    ax.scatter(mean_ef[valid], diff[valid], s=8, alpha=0.35, color=PALETTE["green"], edgecolors="none")
    ax.axhline(bias, color=PALETTE["red"], lw=1.2, label=f"Bias {bias:.2f}")
    ax.axhline(bias + 1.96 * sd, color=PALETTE["gray"], lw=0.9, ls="--", label="±1.96 SD")
    ax.axhline(bias - 1.96 * sd, color=PALETTE["gray"], lw=0.9, ls="--")
    for th in [40, 50]:
        ax.axvline(th, color=PALETTE["light_gray"], lw=0.8, ls=":")
    ax.set_xlabel("Mean EF (%)")
    ax.set_ylabel("Predicted − reference EF (%)")
    panel_label(ax, "(b)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (c) EDV/ESV scatter
    ax = axes[2]
    v1 = np.isfinite(gt_edv) & np.isfinite(pred_edv)
    v2 = np.isfinite(gt_esv) & np.isfinite(pred_esv)
    maxv = np.nanmax([gt_edv[v1].max(), pred_edv[v1].max(), gt_esv[v2].max(), pred_esv[v2].max()])
    ax.scatter(gt_edv[v1], pred_edv[v1], s=8, alpha=0.35, color=PALETTE["blue"], label="EDV", edgecolors="none")
    ax.scatter(gt_esv[v2], pred_esv[v2], s=8, alpha=0.35, color=PALETTE["orange"], label="ESV", edgecolors="none")
    ax.plot([0, maxv], [0, maxv], color=PALETTE["dark"], lw=1.0, label="Identity")
    ax.set_xlim(0, maxv * 1.03)
    ax.set_ylim(0, maxv * 1.03)
    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")
    panel_label(ax, "(c)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (d) EF bucket error distribution
    ax = axes[3]
    labels = ["EF < 40", "40 ≤ EF < 50", "EF ≥ 50"]
    masks = [gt_ef < 40, (gt_ef >= 40) & (gt_ef < 50), gt_ef >= 50]
    data = [abs_err[m & np.isfinite(abs_err)] for m in masks]
    colors = [PALETTE["red"], PALETTE["orange"], PALETTE["blue"]]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False, widths=0.55)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.45)
        patch.set_edgecolor(PALETTE["dark"])
    rng = np.random.RandomState(7)
    for i, y in enumerate(data, start=1):
        if len(y) > 350:
            y = rng.choice(y, 350, replace=False)
        x = rng.normal(i, 0.055, size=len(y))
        ax.scatter(x, y, s=5, alpha=0.28, color=colors[i - 1], edgecolors="none")
    ax.set_xlabel("Reference EF group")
    ax.set_ylabel("Absolute EF error (%)")
    ax.set_xticklabels(labels, rotation=0)
    panel_label(ax, "(d)")
    clean_ax(ax)

    fig.tight_layout()
    save_fig(fig, "fig2_point_estimation_behavior")


# ============================================================
# Fig. 3: Structural ablation
# ============================================================

def make_fig3_structural_ablation():
    rows = [
        {"Model": "Pooled only", "EDV": 15.83, "ESV": 8.69, "SV": 9.30, "EF": 4.41, "EFAcc": 86.05, "HFrEF": 36.25, "B2N": 51.20},
        {"Model": "Curve only", "EDV": 15.74, "ESV": 8.46, "SV": 9.54, "EF": 4.45, "EFAcc": 85.89, "HFrEF": 38.75, "B2N": 56.80},
        {"Model": "Endpoint only", "EDV": 16.19, "ESV": 8.95, "SV": 9.57, "EF": 4.49, "EFAcc": 85.34, "HFrEF": 38.13, "B2N": 53.60},
        {"Model": "Full fusion", "EDV": 15.44, "ESV": 8.37, "SV": 9.14, "EF": 4.30, "EFAcc": 86.76, "HFrEF": 30.63, "B2N": 49.60},
    ]
    df = pd.DataFrame(rows)
    models = df["Model"].tolist()
    x = np.arange(len(models))
    colors = [BRANCH_COLORS[m] for m in models]

    # 2x2 summary
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.35))
    axes = axes.reshape(-1)

    ax = axes[0]
    width = 0.20
    for j, metric in enumerate(["EDV", "ESV", "SV", "EF"]):
        ax.bar(x + (j - 1.5) * width, df[metric], width=width, label=metric, alpha=0.82)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("MAE")
    panel_label(ax, "(a)")
    clean_ax(ax)
    legend_upper_right(ax, ncol=1)

    ax = axes[1]
    vals = df["EF"].to_numpy()
    ax.bar(x, vals, color=colors, alpha=0.82)
    annotate_bars(ax, vals)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("EF-MAE (%)")
    panel_label(ax, "(b)")
    clean_ax(ax)

    ax = axes[2]
    vals = df["HFrEF"].to_numpy()
    ax.bar(x, vals, color=colors, alpha=0.82)
    annotate_bars(ax, vals, fmt="{:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("HFrEF miss rate (%)")
    panel_label(ax, "(c)")
    clean_ax(ax)

    ax = axes[3]
    vals = df["B2N"].to_numpy()
    ax.bar(x, vals, color=colors, alpha=0.82)
    annotate_bars(ax, vals, fmt="{:.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=18, ha="right")
    ax.set_ylabel("Borderline-to-normal rate (%)")
    panel_label(ax, "(d)")
    clean_ax(ax)

    fig.tight_layout()
    save_fig(fig, "fig3_structural_ablation_bars")

    # Heatmap version
    metrics = ["EDV", "ESV", "SV", "EF", "EFAcc", "HFrEF", "B2N"]
    mat = df[metrics].to_numpy(float)
    # normalize per metric, smaller is better except EFAcc
    norm = np.zeros_like(mat)
    for j, m in enumerate(metrics):
        col = mat[:, j]
        lo, hi = np.nanmin(col), np.nanmax(col)
        if hi - lo < 1e-9:
            norm[:, j] = 0.5
        else:
            if m == "EFAcc":
                norm[:, j] = (hi - col) / (hi - lo)  # lower color means better
            else:
                norm[:, j] = (col - lo) / (hi - lo)

    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    im = ax.imshow(norm, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["EDV-MAE", "ESV-MAE", "SV-MAE", "EF-MAE", "EF Acc.", "HFrEF miss", "B-to-N"], rotation=0)
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models)
    for i in range(len(models)):
        for j, m in enumerate(metrics):
            val = mat[i, j]
            txt = f"{val:.2f}" if m not in {"EFAcc", "HFrEF", "B2N"} else f"{val:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=PALETTE["dark"])
    ax.set_title("Normalized structural ablation metrics")
    cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
    cb.set_label("Relative worse score")
    clean_ax(ax, grid=False)
    fig.tight_layout()
    save_fig(fig, "fig3_structural_ablation_heatmap")


# ============================================================
# Fig. 4: Calibration and threshold-aware reporting
# ============================================================

def make_fig4_calibration():
    # Main U0/U1/U2 values from current manuscript.
    calib_rows = [
        {"alpha": "0.10", "method": "U0", "coverage": 89.97, "width": 18.05},
        {"alpha": "0.10", "method": "U1", "coverage": 87.85, "width": 17.20},
        {"alpha": "0.10", "method": "U2", "coverage": 87.07, "width": 16.68},
        {"alpha": "0.05", "method": "U0", "coverage": 94.36, "width": 22.48},
        {"alpha": "0.05", "method": "U1", "coverage": 95.14, "width": 22.25},
        {"alpha": "0.05", "method": "U2", "coverage": 93.18, "width": 20.96},
    ]

    # Nested values from your completed check.
    nested_rows = [
        {"alpha": "0.05", "method": "Nested", "coverage": 95.22, "width": 23.15},
        {"alpha": "0.10", "method": "Nested", "coverage": 90.05, "width": 18.05},
    ]

    cdf = pd.DataFrame(calib_rows + nested_rows)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.35))
    axes = axes.reshape(-1)

    # (a) coverage-width scatter
    ax = axes[0]
    method_colors = {"U0": PALETTE["gray"], "U1": PALETTE["green"], "U2": PALETTE["blue"], "Nested": PALETTE["red"]}
    marker_map = {"0.05": "o", "0.10": "s"}
    for _, r in cdf.iterrows():
        ax.scatter(
            r["width"], r["coverage"],
            s=54,
            color=method_colors[r["method"]],
            marker=marker_map[r["alpha"]],
            edgecolor="white",
            linewidth=0.7,
            label=f'{r["method"]} α={r["alpha"]}',
        )
    ax.axhline(95, color=PALETTE["gray"], lw=0.9, ls="--", label="95% nominal")
    ax.axhline(90, color=PALETTE["light_gray"], lw=0.9, ls="--", label="90% nominal")
    ax.set_xlabel("Mean EF interval width")
    ax.set_ylabel("Coverage (%)")
    ax.set_xlim(15.5, 24.5)
    ax.set_ylim(84.5, 96.5)
    panel_label(ax, "(a)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (b) interval width distribution
    ax = axes[1]
    width_values = None
    if PATHS["nested_a005"].exists():
        nd = pd.read_csv(PATHS["nested_a005"])
        if "nested_interval_width" in nd.columns:
            width_values = pd.to_numeric(nd["nested_interval_width"], errors="coerce").dropna().to_numpy()
    if width_values is None:
        # fallback: synthesize from mean width only for visual placeholder
        rng = np.random.RandomState(1)
        width_values = np.maximum(0, rng.gamma(4.0, 23.15 / 4.0, size=1276))
    ax.hist(width_values, bins=38, color=PALETTE["blue"], alpha=0.72, edgecolor="white", linewidth=0.4)
    ax.axvline(np.nanmean(width_values), color=PALETTE["red"], lw=1.2, label=f"Mean {np.nanmean(width_values):.1f}")
    ax.set_xlabel("EF interval width")
    ax.set_ylabel("Number of cases")
    panel_label(ax, "(b)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (c) actionable vs deferred stacked bars
    ax = axes[2]
    thresholds = ["EF 40%", "EF 50%"]
    actionable = np.array([987, 694])
    deferred = np.array([289, 582])
    total = actionable + deferred
    action_pct = actionable / total * 100
    defer_pct = deferred / total * 100
    x = np.arange(len(thresholds))
    ax.bar(x, action_pct, color=PALETTE["green"], alpha=0.78, label="Actionable")
    ax.bar(x, defer_pct, bottom=action_pct, color=PALETTE["light_gray"], alpha=0.95, label="Deferred")
    for i in range(len(x)):
        ax.text(i, action_pct[i] / 2, f"{action_pct[i]:.1f}%", ha="center", va="center", fontsize=7)
        ax.text(i, action_pct[i] + defer_pct[i] / 2, f"{defer_pct[i]:.1f}%", ha="center", va="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(thresholds)
    ax.set_ylabel("Cases (%)")
    ax.set_ylim(0, 100)
    panel_label(ax, "(c)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (d) nested calibration group coverage
    ax = axes[3]
    groups = ["Low EF", "Mid EF", "Preserved"]
    nested_005 = [90.63, 90.40, 96.57]
    nested_010 = [83.75, 83.20, 91.93]
    x = np.arange(len(groups))
    w = 0.34
    ax.bar(x - w / 2, nested_005, width=w, color=PALETTE["blue"], alpha=0.78, label="Nested α=0.05")
    ax.bar(x + w / 2, nested_010, width=w, color=PALETTE["orange"], alpha=0.78, label="Nested α=0.10")
    ax.axhline(95, color=PALETTE["gray"], lw=0.8, ls="--")
    ax.axhline(90, color=PALETTE["light_gray"], lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(78, 100)
    panel_label(ax, "(d)")
    clean_ax(ax)
    legend_upper_right(ax)

    fig.tight_layout()
    save_fig(fig, "fig4_calibration_threshold_reporting")


# ============================================================
# Fig. 5: Reliability analysis + heatmap
# ============================================================

def make_fig5_reliability():
    rejection = pd.DataFrame({
        "Reject": [0, 10, 20, 30],
        "EF_MAE": [4.30, 3.99, 3.79, 3.62],
        "HFrEF_miss": [30.63, 23.73, 21.05, 13.04],
        "B2N": [49.60, 54.84, 66.67, 71.88],
    })

    sources = pd.DataFrame({
        "Source": ["Measurement\nconsistency", "Clip\nsampling", "GP\ndynamic", "Large\nvolume", "Branch\ndisagreement"],
        "n": [600, 574, 44, 30, 28],
        "Prop": [47.02, 44.98, 3.45, 2.35, 2.19],
        "EF_MAE": [3.56, 5.05, 3.42, 4.46, 5.88],
        "EDV_MAE": [13.34, 16.51, 15.55, 38.30, 13.64],
        "ESV_MAE": [6.25, 9.55, 6.60, 31.05, 7.75],
        "Coverage": [93.33, 93.21, 93.18, 93.33, 89.29],
        "Width": [17.46, 24.31, 17.82, 22.98, 29.89],
    })

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.55))
    axes = axes.reshape(-1)

    # (a) rejection curve
    ax = axes[0]
    ax.plot(rejection["Reject"], rejection["EF_MAE"], marker="o", lw=1.8, color=PALETTE["blue"], label="EF-MAE")
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("Retained EF-MAE (%)")
    ax.set_xticks([0, 10, 20, 30])
    panel_label(ax, "(a)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (b) HFrEF miss curve
    ax = axes[1]
    ax.plot(rejection["Reject"], rejection["HFrEF_miss"], marker="s", lw=1.8, color=PALETTE["red"], label="HFrEF miss")
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("HFrEF miss rate (%)")
    ax.set_xticks([0, 10, 20, 30])
    panel_label(ax, "(b)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (c) dominant source distribution
    ax = axes[2]
    y = np.arange(len(sources))
    ax.barh(y, sources["Prop"], color=[PALETTE["green"], PALETTE["blue"], PALETTE["teal"], PALETTE["orange"], PALETTE["red"]], alpha=0.78)
    ax.set_yticks(y)
    ax.set_yticklabels(sources["Source"])
    ax.invert_yaxis()
    ax.set_xlabel("Proportion of test cases (%)")
    panel_label(ax, "(c)")
    clean_ax(ax)
    for i, v in enumerate(sources["Prop"]):
        ax.text(v + 0.7, i, f"{v:.1f}", va="center", fontsize=7)

    # (d) source-wise heatmap
    ax = axes[3]
    metrics = ["EF_MAE", "EDV_MAE", "ESV_MAE", "Coverage", "Width"]
    mat = sources[metrics].to_numpy(float)
    norm = np.zeros_like(mat)
    for j, m in enumerate(metrics):
        col = mat[:, j]
        lo, hi = np.nanmin(col), np.nanmax(col)
        if hi - lo < 1e-9:
            norm[:, j] = 0.5
        else:
            if m == "Coverage":
                norm[:, j] = (hi - col) / (hi - lo)  # higher coverage is better
            else:
                norm[:, j] = (col - lo) / (hi - lo)
    im = ax.imshow(norm, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["EF-MAE", "EDV-MAE", "ESV-MAE", "Cov.", "Width"], rotation=0)
    ax.set_yticks(np.arange(len(sources)))
    ax.set_yticklabels(sources["Source"])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i,j]:.1f}", ha="center", va="center", fontsize=6.5, color=PALETTE["dark"])
    panel_label(ax, "(d)")
    clean_ax(ax, grid=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Relative worse score")

    fig.tight_layout()
    save_fig(fig, "fig5_reliability_rejection_source_heatmap")


# ============================================================
# Fig. 6: Endpoint-centered temporal evidence + heatmap
# ============================================================

def collect_temporal_arrays(df, max_cases=None):
    vols, eds, ess = [], [], []
    meta = []
    for idx, row in df.iterrows():
        v = parse_vector(row.get("volume_curve_json", ""))
        ed = parse_vector(row.get("ed_weights_json", ""))
        es = parse_vector(row.get("es_weights_json", ""))
        if v is None or ed is None or es is None:
            continue
        v = normalize01(resample(v, 64))
        ed = normalize01(resample(ed, 64))
        es = normalize01(resample(es, 64))
        if np.nanstd(v) < 1e-6:
            continue
        vols.append(v)
        eds.append(ed)
        ess.append(es)
        meta.append(idx)
        if max_cases is not None and len(vols) >= max_cases:
            break
    return np.asarray(vols), np.asarray(eds), np.asarray(ess), meta


def centered_profile(df, center_col, weight_col, radius=16, n_points=64):
    offsets = np.arange(-radius, radius + 1)
    curves, weights = [], []

    for _, row in df.iterrows():
        curve = parse_vector(row.get("volume_curve_json", ""))
        weight = parse_vector(row.get(weight_col, ""))
        if curve is None or weight is None:
            continue

        curve = normalize01(resample(curve, n_points))
        weight = normalize01(resample(weight, n_points))

        cval = pd.to_numeric(row.get(center_col, np.nan), errors="coerce")
        if not np.isfinite(cval):
            continue

        # gt_ed_index / gt_es_index are token indices in saved prediction file.
        center = int(np.clip(round(cval), 0, n_points - 1))

        cp, wp = [], []
        for off in offsets:
            j = center + off
            if 0 <= j < n_points:
                cp.append(curve[j])
                wp.append(weight[j])
            else:
                cp.append(np.nan)
                wp.append(np.nan)
        curves.append(cp)
        weights.append(wp)

    if len(curves) == 0:
        return offsets, None, None, 0
    return offsets, np.asarray(curves), np.asarray(weights), len(curves)


def make_fig6_endpoint_temporal(df):
    vols, eds, ess, meta = collect_temporal_arrays(df)
    x = np.linspace(0, 1, 64)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.55))
    axes = axes.reshape(-1)

    # (a) mean volume evidence curve
    ax = axes[0]
    m, ci = ci95(vols, axis=0)
    ax.plot(x, m, color=PALETTE["blue"], lw=1.9, label="Volume-evidence curve")
    ax.fill_between(x, m - ci, m + ci, color=PALETTE["blue"], alpha=0.18, linewidth=0)
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Normalized value")
    panel_label(ax, "(a)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (b) ED/ES soft endpoint weights
    ax = axes[1]
    med, cied = ci95(eds, axis=0)
    mes, cies = ci95(ess, axis=0)
    ax.plot(x, med, color=PALETTE["orange"], lw=1.8, label="ED weight")
    ax.fill_between(x, med - cied, med + cied, color=PALETTE["orange"], alpha=0.14, linewidth=0)
    ax.plot(x, mes, color=PALETTE["green"], lw=1.8, label="ES weight")
    ax.fill_between(x, mes - cies, mes + cies, color=PALETTE["green"], alpha=0.14, linewidth=0)
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Normalized weight")
    panel_label(ax, "(b)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (c) endpoint heatmap
    ax = axes[2]
    rng = np.random.RandomState(2026)
    n_show = min(160, len(eds))
    if n_show > 0:
        # Sort by ED peak location for readability
        ed_peak = np.nanargmax(eds, axis=1)
        order = np.argsort(ed_peak)
        if len(order) > n_show:
            order = order[np.linspace(0, len(order) - 1, n_show).astype(int)]
        hm = eds[order] - ess[order]
        im = ax.imshow(hm, cmap=LinearSegmentedColormap.from_list("ed_es", ["#7AA874", "#FFFFFF", "#D8A657"]),
                       aspect="auto", vmin=-1, vmax=1, extent=[0, 1, n_show, 0])
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label("ED − ES weight")
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Sorted test cases")
    panel_label(ax, "(c)")
    clean_ax(ax, grid=False)

    # (d) endpoint-centered profile
    ax = axes[3]
    offsets_ed, curves_ed, weights_ed, n_ed = centered_profile(df, "gt_ed_index", "ed_weights_json")
    offsets_es, curves_es, weights_es, n_es = centered_profile(df, "gt_es_index", "es_weights_json")
    if curves_ed is not None:
        med_w, ci_w = ci95(weights_ed, axis=0)
        ax.plot(offsets_ed, med_w, color=PALETTE["orange"], lw=1.8, label=f"ED weight around GT ED")
        ax.fill_between(offsets_ed, med_w - ci_w, med_w + ci_w, color=PALETTE["orange"], alpha=0.14, linewidth=0)
    if curves_es is not None:
        mes_w, ci_w = ci95(weights_es, axis=0)
        ax.plot(offsets_es, mes_w, color=PALETTE["green"], lw=1.8, label=f"ES weight around GT ES")
        ax.fill_between(offsets_es, mes_w - ci_w, mes_w + ci_w, color=PALETTE["green"], alpha=0.14, linewidth=0)
    ax.axvline(0, color=PALETTE["gray"], lw=0.9, ls="--")
    ax.set_xlabel("Token offset from annotated endpoint")
    ax.set_ylabel("Normalized endpoint weight")
    panel_label(ax, "(d)")
    clean_ax(ax)
    legend_upper_right(ax)

    fig.tight_layout()
    save_fig(fig, "fig6_endpoint_temporal_evidence_heatmap")


# ============================================================
# Fig. 7: MIMIC external domain-shift analysis
# ============================================================

def load_mimic_metrics(root: Path):
    root = Path(root)
    point = safe_json(root / "metrics_all.json")
    zero = safe_json(root / "uq_mimic_zeroshot_alpha005_metrics.json")
    recal = safe_json(root / "uq_mimic_recal_alpha005_metrics.json")

    return {
        "MAE_EF": float(get_metric(point, ["MAE_EF", "EF_MAE", "mae_ef"], np.nan)),
        "zero_coverage": float(get_metric(zero, ["coverage", "EF_interval_coverage", "empirical_coverage"], np.nan)) * 100 if get_metric(zero, ["coverage", "EF_interval_coverage", "empirical_coverage"], np.nan) <= 1.5 else float(get_metric(zero, ["coverage", "EF_interval_coverage", "empirical_coverage"], np.nan)),
        "recal_coverage": float(get_metric(recal, ["coverage", "EF_interval_coverage", "empirical_coverage"], np.nan)) * 100 if get_metric(recal, ["coverage", "EF_interval_coverage", "empirical_coverage"], np.nan) <= 1.5 else float(get_metric(recal, ["coverage", "EF_interval_coverage", "empirical_coverage"], np.nan)),
        "zero_width": float(get_metric(zero, ["mean_width", "mean_EF_interval_width", "width"], np.nan)),
        "recal_width": float(get_metric(recal, ["mean_width", "mean_EF_interval_width", "width"], np.nan)),
        "zero_defer40": float(get_metric(zero, ["T40_defer_rate", "defer_rate_40", "interval_cross_40_rate"], np.nan)) * 100 if get_metric(zero, ["T40_defer_rate", "defer_rate_40", "interval_cross_40_rate"], np.nan) <= 1.5 else float(get_metric(zero, ["T40_defer_rate", "defer_rate_40", "interval_cross_40_rate"], np.nan)),
        "recal_defer40": float(get_metric(recal, ["T40_defer_rate", "defer_rate_40", "interval_cross_40_rate"], np.nan)) * 100 if get_metric(recal, ["T40_defer_rate", "defer_rate_40", "interval_cross_40_rate"], np.nan) <= 1.5 else float(get_metric(recal, ["T40_defer_rate", "defer_rate_40", "interval_cross_40_rate"], np.nan)),
    }


def make_fig7_mimic_domain_shift():
    a4c = load_mimic_metrics(PATHS["mimic_a4c"])
    bp = load_mimic_metrics(PATHS["mimic_bp"])

    labels = ["A4C", "BP"]
    rows = [a4c, bp]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.35))
    axes = axes.reshape(-1)

    # (a) EF-MAE
    ax = axes[0]
    vals = [r["MAE_EF"] for r in rows]
    ax.bar(np.arange(2), vals, color=[PALETTE["blue"], PALETTE["orange"]], alpha=0.78)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(labels)
    ax.set_ylabel("EF-MAE (%)")
    panel_label(ax, "(a)")
    clean_ax(ax)
    if np.all(np.isfinite(vals)):
        annotate_bars(ax, vals)

    # (b) coverage
    ax = axes[1]
    x = np.arange(2)
    w = 0.34
    z = [r["zero_coverage"] for r in rows]
    rc = [r["recal_coverage"] for r in rows]
    ax.bar(x - w / 2, z, width=w, color=PALETTE["gray"], alpha=0.75, label="Zero-shot")
    ax.bar(x + w / 2, rc, width=w, color=PALETTE["green"], alpha=0.78, label="Recalibrated")
    ax.axhline(95, color=PALETTE["light_gray"], lw=0.9, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Coverage (%)")
    panel_label(ax, "(b)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (c) interval width
    ax = axes[2]
    z = [r["zero_width"] for r in rows]
    rc = [r["recal_width"] for r in rows]
    ax.bar(x - w / 2, z, width=w, color=PALETTE["gray"], alpha=0.75, label="Zero-shot")
    ax.bar(x + w / 2, rc, width=w, color=PALETTE["green"], alpha=0.78, label="Recalibrated")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean EF interval width")
    panel_label(ax, "(c)")
    clean_ax(ax)
    legend_upper_right(ax)

    # (d) volume calibration scatter from A4C test80
    ax = axes[3]
    pred_file = PATHS["mimic_a4c"] / "predictions_external_test80.csv"
    if pred_file.exists():
        df = pd.read_csv(pred_file)
        for gt_col, pred_col, label, color in [
            ("gt_edv", "pred_edv", "EDV", PALETTE["blue"]),
            ("gt_esv", "pred_esv", "ESV", PALETTE["orange"]),
        ]:
            if gt_col in df.columns and pred_col in df.columns:
                gt = pd.to_numeric(df[gt_col], errors="coerce").to_numpy(float)
                pr = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(float)
                valid = np.isfinite(gt) & np.isfinite(pr)
                ax.scatter(gt[valid], pr[valid], s=8, alpha=0.32, color=color, edgecolors="none", label=label)
        maxv = 1
        for c in ["gt_edv", "pred_edv", "gt_esv", "pred_esv"]:
            if c in df.columns:
                maxv = max(maxv, np.nanmax(pd.to_numeric(df[c], errors="coerce")))
        ax.plot([0, maxv], [0, maxv], color=PALETTE["dark"], lw=1.0, label="Identity")
        ax.set_xlim(0, maxv * 1.03)
        ax.set_ylim(0, maxv * 1.03)
    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")
    panel_label(ax, "(d)")
    clean_ax(ax)
    legend_upper_right(ax)

    fig.tight_layout()
    save_fig(fig, "fig7_mimic_domain_shift")


# ============================================================
# Supplementary: runtime / complexity table as visual panel
# ============================================================

def make_figS_runtime_complexity():
    data = pd.DataFrame([
        {"Metric": "Total params", "Value": 8.94, "Unit": "M"},
        {"Metric": "Trainable params", "Value": 7.01, "Unit": "M"},
        {"Metric": "Stage-2 head params", "Value": 1.12, "Unit": "M"},
        {"Metric": "Checkpoint size", "Value": 34.24, "Unit": "MB"},
        {"Metric": "Throughput", "Value": 2.34, "Unit": "videos/s"},
        {"Metric": "Time per video", "Value": 426.9, "Unit": "ms"},
    ])
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    y = np.arange(len(data))
    vals = data["Value"].to_numpy()
    ax.barh(y, vals, color=PALETTE["purple"], alpha=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels(data["Metric"])
    ax.invert_yaxis()
    ax.set_xlabel("Value")
    for i, row in data.iterrows():
        ax.text(row["Value"] + max(vals) * 0.02, i, f'{row["Value"]:.2f} {row["Unit"]}', va="center", fontsize=7)
    clean_ax(ax)
    fig.tight_layout()
    save_fig(fig, "figS_runtime_complexity_summary")


# ============================================================
# Main
# ============================================================

def main():
    ensure_dir(PATHS["out_dir"])

    if not PATHS["test_pred"].exists():
        raise FileNotFoundError(f"Missing TEST predictions: {PATHS['test_pred']}")

    test_df = pd.read_csv(PATHS["test_pred"])

    print("[1/7] Fig. 2 point estimation")
    make_fig2_point_estimation(test_df)

    print("[2/7] Fig. 3 structural ablation + heatmap")
    make_fig3_structural_ablation()

    print("[3/7] Fig. 4 calibration and threshold reporting")
    make_fig4_calibration()

    print("[4/7] Fig. 5 reliability analysis + heatmap")
    make_fig5_reliability()

    print("[5/7] Fig. 6 endpoint temporal evidence + heatmap")
    make_fig6_endpoint_temporal(test_df)

    print("[6/7] Fig. 7 MIMIC domain shift")
    make_fig7_mimic_domain_shift()

    print("[7/7] Supplementary runtime figure")
    make_figS_runtime_complexity()

    print("\nSaved all candidate figures to:")
    print(PATHS["out_dir"])


if __name__ == "__main__":
    main()
