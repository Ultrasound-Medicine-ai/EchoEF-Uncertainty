from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# ============================================================
# Paths
# ============================================================

RUN = "stage2_tim_v2_one_shot_tracing_fixed"

PRED_TEST = Path(f"outputs/{RUN}/checkpoints/eval_test_10clips_best_mae/predictions.csv")
OUT_DIR = Path(f"outputs/{RUN}/paper_candidate_figs_ieee_color_v2_clean")

MIMIC_A4C = Path(f"outputs/{RUN}/mimic_external_a4c_5clips")
MIMIC_BP = Path(f"outputs/{RUN}/mimic_external_bp_5clips")


# ============================================================
# IEEE-style low-saturation palette
# ============================================================

COLORS = {
    "blue": "#6B8EAE",
    "blue_dark": "#4F6F8F",
    "orange": "#D9A441",
    "red": "#C97C7C",
    "green": "#72A276",
    "purple": "#9A8AB8",
    "teal": "#70A9A1",
    "gray": "#6E6E6E",
    "light_gray": "#D8D8D8",
    "black": "#333333",
}

CMAP_HEAT = LinearSegmentedColormap.from_list(
    "ieee_heat",
    ["#F7F7F7", "#DCE8F2", "#B9D6C2", "#E0C879", "#C97C7C"]
)

CMAP_ED_ES = LinearSegmentedColormap.from_list(
    "ed_es_weight",
    ["#72A276", "#FFFFFF", "#D9A441"]
)


# ============================================================
# Matplotlib global style
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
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


# ============================================================
# Utility
# ============================================================

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name: str):
    ensure_dir(OUT_DIR)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style_axis(ax, grid=True):
    """
    IEEE-like complete axis box.
    Do not hide top/right spines.
    """
    if grid:
        ax.grid(True, linestyle="--", alpha=0.25)
    for side in ["left", "right", "top", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.75)
        ax.spines[side].set_color(COLORS["black"])
    ax.tick_params(direction="out", length=3.0, width=0.75)


def safe_inside_legend(ax, loc="upper right"):
    """
    Use only for sparse plots / bar plots.
    Do not use on dense scatter unless necessary.
    """
    leg = ax.legend(
        loc=loc,
        frameon=True,
        fancybox=False,
        framealpha=0.95,
        edgecolor="#BFBFBF",
        borderpad=0.30,
        handlelength=1.7,
        handletextpad=0.45,
    )
    return leg


def save_single_and_return(fig, name):
    save_fig(fig, name)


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


def safe_json(path: Path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def get_metric(d, candidates, default=np.nan):
    if not isinstance(d, dict):
        return default
    lower = {str(k).lower(): k for k in d.keys()}
    for c in candidates:
        if c in d:
            return d[c]
        if c.lower() in lower:
            return d[lower[c.lower()]]
    return default


def annotate_bars(ax, values, fmt="{:.2f}", offset_ratio=0.025):
    vals = np.asarray(values, dtype=float)
    ymax = np.nanmax(vals) if len(vals) else 1
    for i, v in enumerate(vals):
        ax.text(
            i,
            v + ymax * offset_ratio,
            fmt.format(v),
            ha="center",
            va="bottom",
            fontsize=7,
            color=COLORS["black"],
        )


# ============================================================
# Fig. 2: EchoNet point-estimation behavior
# ============================================================

def fig2a_ef_scatter(df, save_name="fig2a_ef_scatter"):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)
    valid = np.isfinite(gt) & np.isfinite(pred)

    mae = np.nanmean(np.abs(pred[valid] - gt[valid]))
    r = np.corrcoef(gt[valid], pred[valid])[0, 1]

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.scatter(gt[valid], pred[valid], s=6, alpha=0.42, color=COLORS["blue"], edgecolors="none")

    lo = min(np.nanmin(gt[valid]), np.nanmin(pred[valid])) - 2
    hi = max(np.nanmax(gt[valid]), np.nanmax(pred[valid])) + 2
    ax.plot([lo, hi], [lo, hi], color=COLORS["black"], lw=1.0)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Reference EF (%)")
    ax.set_ylabel("Predicted EF (%)")

    ax.text(
        0.97, 0.95,
        f"MAE = {mae:.2f}\nr = {r:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=COLORS["black"],
    )

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, save_name)


def fig2b_bland_altman(df, save_name="fig2b_bland_altman"):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)
    mean_ef = 0.5 * (gt + pred)
    diff = pred - gt
    valid = np.isfinite(mean_ef) & np.isfinite(diff)

    bias = np.nanmean(diff[valid])
    sd = np.nanstd(diff[valid])
    upper = bias + 1.96 * sd
    lower = bias - 1.96 * sd

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.scatter(mean_ef[valid], diff[valid], s=7, alpha=0.35, color=COLORS["green"], edgecolors="none")
    ax.axhline(bias, color=COLORS["black"], lw=0.9)
    ax.axhline(upper, color=COLORS["red"], lw=0.9, ls="--")
    ax.axhline(lower, color=COLORS["red"], lw=0.9, ls="--")

    ax.text(
        0.97, 0.95,
        f"Bias = {bias:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=COLORS["black"],
    )

    ax.set_xlabel("Mean EF (%)")
    ax.set_ylabel("Predicted − reference EF (%)")

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, save_name)


def fig2c_volume_scatter(df, save_name="fig2c_volume_scatter"):
    gt_edv = pd.to_numeric(df["gt_edv"], errors="coerce").to_numpy(float)
    pred_edv = pd.to_numeric(df["pred_edv"], errors="coerce").to_numpy(float)
    gt_esv = pd.to_numeric(df["gt_esv"], errors="coerce").to_numpy(float)
    pred_esv = pd.to_numeric(df["pred_esv"], errors="coerce").to_numpy(float)

    v_edv = np.isfinite(gt_edv) & np.isfinite(pred_edv)
    v_esv = np.isfinite(gt_esv) & np.isfinite(pred_esv)

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.scatter(gt_edv[v_edv], pred_edv[v_edv], s=7, alpha=0.35, color=COLORS["blue"], label="EDV", edgecolors="none")
    ax.scatter(gt_esv[v_esv], pred_esv[v_esv], s=7, alpha=0.35, color=COLORS["orange"], label="ESV", edgecolors="none")

    maxv = np.nanmax([gt_edv[v_edv].max(), pred_edv[v_edv].max(), gt_esv[v_esv].max(), pred_esv[v_esv].max()])
    ax.plot([0, maxv], [0, maxv], color=COLORS["black"], lw=1.0)

    ax.set_xlim(0, maxv * 1.02)
    ax.set_ylim(0, maxv * 1.02)
    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")

    # This legend usually sits in an empty top-right region; keep it small.
    safe_inside_legend(ax, loc="upper right")

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, save_name)


def fig2d_ef_error_distribution(df, save_name="fig2d_ef_error_distribution"):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)
    err = np.abs(pred - gt)

    labels = ["EF < 40", "EF 40–50", "EF ≥ 50"]
    masks = [gt < 40, (gt >= 40) & (gt < 50), gt >= 50]
    data = [err[m & np.isfinite(err)] for m in masks]
    colors = [COLORS["red"], COLORS["orange"], COLORS["blue"]]

    fig, ax = plt.subplots(figsize=(3.45, 2.55))

    bp = ax.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        showfliers=False,
        widths=0.55,
    )

    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.45)
        patch.set_edgecolor(COLORS["black"])

    for item in ["whiskers", "caps", "medians"]:
        for line in bp[item]:
            line.set_color(COLORS["black"])
            line.set_linewidth(0.8)

    rng = np.random.RandomState(2026)
    for i, y in enumerate(data, start=1):
        y_plot = y
        if len(y_plot) > 300:
            y_plot = rng.choice(y_plot, 300, replace=False)
        x = rng.normal(i, 0.045, size=len(y_plot))
        ax.scatter(x, y_plot, s=5, alpha=0.25, color=colors[i - 1], edgecolors="none")

    ax.set_xlabel("Reference EF group")
    ax.set_ylabel("Absolute EF error (%)")

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, save_name)


def make_fig2_combined(df):
    """
    Combined version without internal panel labels.
    Individual panels are generated separately above.
    """
    gt = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)
    valid = np.isfinite(gt) & np.isfinite(pred)

    gt_edv = pd.to_numeric(df["gt_edv"], errors="coerce").to_numpy(float)
    pred_edv = pd.to_numeric(df["pred_edv"], errors="coerce").to_numpy(float)
    gt_esv = pd.to_numeric(df["gt_esv"], errors="coerce").to_numpy(float)
    pred_esv = pd.to_numeric(df["pred_esv"], errors="coerce").to_numpy(float)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.20))
    ax = axes[0, 0]
    mae = np.nanmean(np.abs(pred[valid] - gt[valid]))
    r = np.corrcoef(gt[valid], pred[valid])[0, 1]
    ax.scatter(gt[valid], pred[valid], s=5, alpha=0.42, color=COLORS["blue"], edgecolors="none")
    lo = min(np.nanmin(gt[valid]), np.nanmin(pred[valid])) - 2
    hi = max(np.nanmax(gt[valid]), np.nanmax(pred[valid])) + 2
    ax.plot([lo, hi], [lo, hi], color=COLORS["black"], lw=1.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Reference EF (%)")
    ax.set_ylabel("Predicted EF (%)")
    ax.text(0.97, 0.95, f"MAE = {mae:.2f}\nr = {r:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=7)
    style_axis(ax)

    ax = axes[0, 1]
    mean_ef = 0.5 * (gt + pred)
    diff = pred - gt
    valid2 = np.isfinite(mean_ef) & np.isfinite(diff)
    bias = np.nanmean(diff[valid2])
    sd = np.nanstd(diff[valid2])
    ax.scatter(mean_ef[valid2], diff[valid2], s=5, alpha=0.35, color=COLORS["green"], edgecolors="none")
    ax.axhline(bias, color=COLORS["black"], lw=0.9)
    ax.axhline(bias + 1.96 * sd, color=COLORS["red"], lw=0.9, ls="--")
    ax.axhline(bias - 1.96 * sd, color=COLORS["red"], lw=0.9, ls="--")
    ax.text(0.97, 0.95, f"Bias = {bias:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=7)
    ax.set_xlabel("Mean EF (%)")
    ax.set_ylabel("Predicted − reference EF (%)")
    style_axis(ax)

    ax = axes[1, 0]
    v_edv = np.isfinite(gt_edv) & np.isfinite(pred_edv)
    v_esv = np.isfinite(gt_esv) & np.isfinite(pred_esv)
    ax.scatter(gt_edv[v_edv], pred_edv[v_edv], s=5, alpha=0.35, color=COLORS["blue"], label="EDV", edgecolors="none")
    ax.scatter(gt_esv[v_esv], pred_esv[v_esv], s=5, alpha=0.35, color=COLORS["orange"], label="ESV", edgecolors="none")
    maxv = np.nanmax([gt_edv[v_edv].max(), pred_edv[v_edv].max(), gt_esv[v_esv].max(), pred_esv[v_esv].max()])
    ax.plot([0, maxv], [0, maxv], color=COLORS["black"], lw=1.0)
    ax.set_xlim(0, maxv * 1.02)
    ax.set_ylim(0, maxv * 1.02)
    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)

    ax = axes[1, 1]
    err = np.abs(pred - gt)
    labels = ["EF < 40", "EF 40–50", "EF ≥ 50"]
    masks = [gt < 40, (gt >= 40) & (gt < 50), gt >= 50]
    data = [err[m & np.isfinite(err)] for m in masks]
    colors = [COLORS["red"], COLORS["orange"], COLORS["blue"]]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False, widths=0.55)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.45)
        patch.set_edgecolor(COLORS["black"])
    for item in ["whiskers", "caps", "medians"]:
        for line in bp[item]:
            line.set_color(COLORS["black"])
            line.set_linewidth(0.8)
    ax.set_xlabel("Reference EF group")
    ax.set_ylabel("Absolute EF error (%)")
    style_axis(ax)

    fig.tight_layout()
    save_fig(fig, "fig2_point_estimation_combined")


# ============================================================
# Fig. 3: Structural ablation
# ============================================================

def make_structural_ablation_data():
    return pd.DataFrame([
        {"Model": "Pooled only", "EDV": 15.83, "ESV": 8.69, "SV": 9.30, "EF": 4.41, "EFAcc": 86.05, "HFrEF": 36.25, "B2N": 51.20},
        {"Model": "Curve only", "EDV": 15.74, "ESV": 8.46, "SV": 9.54, "EF": 4.45, "EFAcc": 85.89, "HFrEF": 38.75, "B2N": 56.80},
        {"Model": "Endpoint only", "EDV": 16.19, "ESV": 8.95, "SV": 9.57, "EF": 4.49, "EFAcc": 85.34, "HFrEF": 38.13, "B2N": 53.60},
        {"Model": "Full fusion", "EDV": 15.44, "ESV": 8.37, "SV": 9.14, "EF": 4.30, "EFAcc": 86.76, "HFrEF": 30.63, "B2N": 49.60},
    ])


def bar_panel(df, metric, ylabel, save_name, fmt="{:.2f}"):
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]
    x = np.arange(len(df))
    vals = df[metric].to_numpy(float)

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.bar(x, vals, color=colors, alpha=0.75, edgecolor="none")
    annotate_bars(ax, vals, fmt=fmt)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, save_name)


def fig3a_multimetric_ablation(df):
    fig, ax = plt.subplots(figsize=(3.90, 2.75))
    x = np.arange(len(df))
    width = 0.18
    metrics = ["EDV", "ESV", "SV", "EF"]
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]

    for j, m in enumerate(metrics):
        ax.bar(x + (j - 1.5) * width, df[m], width=width, color=colors[j], alpha=0.72, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=18, ha="right")
    ax.set_ylabel("MAE")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig3a_structural_ablation_multimetric")


def fig3_heatmap(df):
    metrics = ["EDV", "ESV", "SV", "EF", "EFAcc", "HFrEF", "B2N"]
    display = ["EDV-MAE", "ESV-MAE", "SV-MAE", "EF-MAE", "EF Acc.", "HFrEF miss", "B-to-N"]

    mat = df[metrics].to_numpy(float)
    norm = np.zeros_like(mat)

    for j, m in enumerate(metrics):
        col = mat[:, j]
        lo, hi = np.nanmin(col), np.nanmax(col)
        if hi - lo < 1e-9:
            norm[:, j] = 0.5
        else:
            if m == "EFAcc":
                norm[:, j] = (hi - col) / (hi - lo)
            else:
                norm[:, j] = (col - lo) / (hi - lo)

    fig, ax = plt.subplots(figsize=(7.16, 2.35))
    im = ax.imshow(norm, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(display, rotation=0)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["Model"])

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text = f"{val:.2f}" if metrics[j] not in {"EFAcc", "HFrEF", "B2N"} else f"{val:.1f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color=COLORS["black"])

    cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
    cb.set_label("Relative worse score")

    style_axis(ax, grid=False)
    fig.tight_layout()
    save_fig(fig, "fig3_structural_ablation_heatmap")


def make_fig3_all():
    df = make_structural_ablation_data()

    fig3a_multimetric_ablation(df)
    bar_panel(df, "EF", "EF-MAE (%)", "fig3b_structural_ablation_ef_mae", "{:.2f}")
    bar_panel(df, "HFrEF", "HFrEF miss rate (%)", "fig3c_structural_ablation_hfref_miss", "{:.1f}")
    bar_panel(df, "B2N", "Borderline-to-normal rate (%)", "fig3d_structural_ablation_b2n", "{:.1f}")
    fig3_heatmap(df)

    # Combined version
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.10))
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]
    x = np.arange(len(df))

    ax = axes[0, 0]
    width = 0.18
    for j, m in enumerate(["EDV", "ESV", "SV", "EF"]):
        ax.bar(x + (j - 1.5) * width, df[m], width=width, alpha=0.72, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=18, ha="right")
    ax.set_ylabel("MAE")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)

    for ax, metric, ylabel, fmt in [
        (axes[0, 1], "EF", "EF-MAE (%)", "{:.2f}"),
        (axes[1, 0], "HFrEF", "HFrEF miss rate (%)", "{:.1f}"),
        (axes[1, 1], "B2N", "Borderline-to-normal rate (%)", "{:.1f}"),
    ]:
        vals = df[metric].to_numpy(float)
        ax.bar(x, vals, color=colors, alpha=0.75, edgecolor="none")
        for i, v in enumerate(vals):
            ax.text(i, v + np.nanmax(vals) * 0.025, fmt.format(v), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(df["Model"], rotation=18, ha="right")
        ax.set_ylabel(ylabel)
        style_axis(ax)

    fig.tight_layout()
    save_fig(fig, "fig3_structural_ablation_combined")


# ============================================================
# Fig. 4: Calibration and threshold-aware reporting
# ============================================================

def make_fig4_all():
    calib = pd.DataFrame([
        {"alpha": "0.10", "method": "U0", "coverage": 89.97, "width": 18.05},
        {"alpha": "0.10", "method": "U1", "coverage": 87.85, "width": 17.20},
        {"alpha": "0.10", "method": "U2", "coverage": 87.07, "width": 16.68},
        {"alpha": "0.05", "method": "U0", "coverage": 94.36, "width": 22.48},
        {"alpha": "0.05", "method": "U1", "coverage": 95.14, "width": 22.25},
        {"alpha": "0.05", "method": "U2", "coverage": 93.18, "width": 20.96},
        {"alpha": "0.05", "method": "Nested", "coverage": 95.22, "width": 23.15},
        {"alpha": "0.10", "method": "Nested", "coverage": 90.05, "width": 18.05},
    ])

    method_colors = {
        "U0": COLORS["gray"],
        "U1": COLORS["green"],
        "U2": COLORS["blue"],
        "Nested": COLORS["red"],
    }
    marker_map = {"0.05": "o", "0.10": "s"}

    # Panel a
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    for _, r in calib.iterrows():
        ax.scatter(
            r["width"], r["coverage"],
            s=42,
            color=method_colors[r["method"]],
            marker=marker_map[r["alpha"]],
            edgecolor="white",
            linewidth=0.6,
        )
        ax.text(r["width"] + 0.08, r["coverage"] + 0.10, f'{r["method"]}', fontsize=6.5)

    ax.axhline(95, color=COLORS["gray"], lw=0.8, ls="--")
    ax.axhline(90, color=COLORS["light_gray"], lw=0.8, ls="--")
    ax.set_xlabel("Mean EF interval width")
    ax.set_ylabel("Coverage (%)")
    ax.set_xlim(15.8, 24.4)
    ax.set_ylim(84.5, 96.5)
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig4a_coverage_width_tradeoff")

    # Panel b
    width_values = None
    nested_path = Path(f"outputs/{RUN}/uq_nested/nested_conformal_alpha050.csv")
    if nested_path.exists():
        nd = pd.read_csv(nested_path)
        if "nested_interval_width" in nd.columns:
            width_values = pd.to_numeric(nd["nested_interval_width"], errors="coerce").dropna().to_numpy()
    if width_values is None:
        width_values = np.array([])

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    if len(width_values) > 0:
        ax.hist(width_values, bins=36, color=COLORS["blue"], alpha=0.72, edgecolor="white", linewidth=0.4)
        ax.axvline(np.nanmean(width_values), color=COLORS["red"], lw=1.0)
        ax.text(0.97, 0.95, f"Mean = {np.nanmean(width_values):.1f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7)
    ax.set_xlabel("EF interval width")
    ax.set_ylabel("Number of cases")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig4b_interval_width_distribution")

    # Panel c
    thresholds = ["EF 40%", "EF 50%"]
    actionable = np.array([987, 694])
    deferred = np.array([289, 582])
    total = actionable + deferred
    action_pct = actionable / total * 100
    defer_pct = deferred / total * 100

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    x = np.arange(len(thresholds))
    ax.bar(x, action_pct, color=COLORS["green"], alpha=0.75, label="Actionable")
    ax.bar(x, defer_pct, bottom=action_pct, color=COLORS["light_gray"], alpha=0.95, label="Deferred")
    for i in range(len(x)):
        ax.text(i, action_pct[i] / 2, f"{action_pct[i]:.1f}%", ha="center", va="center", fontsize=7)
        ax.text(i, action_pct[i] + defer_pct[i] / 2, f"{defer_pct[i]:.1f}%", ha="center", va="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(thresholds)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Cases (%)")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig4c_actionable_deferred")

    # Panel d
    groups = ["Low EF", "Mid EF", "Preserved"]
    nested_005 = [90.63, 90.40, 96.57]
    nested_010 = [83.75, 83.20, 91.93]

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    x = np.arange(len(groups))
    w = 0.34
    ax.bar(x - w / 2, nested_005, width=w, color=COLORS["blue"], alpha=0.75, label="α = 0.05")
    ax.bar(x + w / 2, nested_010, width=w, color=COLORS["orange"], alpha=0.75, label="α = 0.10")
    ax.axhline(95, color=COLORS["gray"], lw=0.8, ls="--")
    ax.axhline(90, color=COLORS["light_gray"], lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Nested coverage (%)")
    ax.set_ylim(78, 100)
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig4d_nested_group_coverage")

    # Combined
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.10))

    ax = axes[0, 0]
    for _, r in calib.iterrows():
        ax.scatter(r["width"], r["coverage"], s=35, color=method_colors[r["method"]],
                   marker=marker_map[r["alpha"]], edgecolor="white", linewidth=0.5)
        ax.text(r["width"] + 0.08, r["coverage"] + 0.10, f'{r["method"]}', fontsize=6)
    ax.axhline(95, color=COLORS["gray"], lw=0.8, ls="--")
    ax.axhline(90, color=COLORS["light_gray"], lw=0.8, ls="--")
    ax.set_xlabel("Mean EF interval width")
    ax.set_ylabel("Coverage (%)")
    ax.set_xlim(15.8, 24.4)
    ax.set_ylim(84.5, 96.5)
    style_axis(ax)

    ax = axes[0, 1]
    if len(width_values) > 0:
        ax.hist(width_values, bins=36, color=COLORS["blue"], alpha=0.72, edgecolor="white", linewidth=0.4)
        ax.axvline(np.nanmean(width_values), color=COLORS["red"], lw=1.0)
    ax.set_xlabel("EF interval width")
    ax.set_ylabel("Number of cases")
    style_axis(ax)

    ax = axes[1, 0]
    ax.bar(x=np.arange(2), height=action_pct, color=COLORS["green"], alpha=0.75, label="Actionable")
    ax.bar(x=np.arange(2), height=defer_pct, bottom=action_pct, color=COLORS["light_gray"], alpha=0.95, label="Deferred")
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(thresholds)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Cases (%)")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)

    ax = axes[1, 1]
    x2 = np.arange(len(groups))
    ax.bar(x2 - w / 2, nested_005, width=w, color=COLORS["blue"], alpha=0.75, label="α = 0.05")
    ax.bar(x2 + w / 2, nested_010, width=w, color=COLORS["orange"], alpha=0.75, label="α = 0.10")
    ax.axhline(95, color=COLORS["gray"], lw=0.8, ls="--")
    ax.axhline(90, color=COLORS["light_gray"], lw=0.8, ls="--")
    ax.set_xticks(x2)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Nested coverage (%)")
    ax.set_ylim(78, 100)
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)

    fig.tight_layout()
    save_fig(fig, "fig4_calibration_threshold_combined")


# ============================================================
# Fig. 5: Reliability source + heatmap
# ============================================================

def make_fig5_all():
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

    # a
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.plot(rejection["Reject"], rejection["EF_MAE"], marker="o", lw=1.6, color=COLORS["blue"])
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("Retained EF-MAE (%)")
    ax.set_xticks([0, 10, 20, 30])
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig5a_rejection_ef_mae")

    # b
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.plot(rejection["Reject"], rejection["HFrEF_miss"], marker="o", lw=1.6, color=COLORS["red"])
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("HFrEF miss rate (%)")
    ax.set_xticks([0, 10, 20, 30])
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig5b_rejection_hfref_miss")

    # c
    fig, ax = plt.subplots(figsize=(3.65, 2.55))
    y = np.arange(len(sources))
    ax.barh(y, sources["Prop"], color=COLORS["green"], alpha=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels(sources["Source"])
    ax.invert_yaxis()
    ax.set_xlabel("Proportion of test cases (%)")
    for i, v in enumerate(sources["Prop"]):
        ax.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=7)
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig5c_uncertainty_source_distribution")

    # d heatmap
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
                norm[:, j] = (hi - col) / (hi - lo)
            else:
                norm[:, j] = (col - lo) / (hi - lo)

    fig, ax = plt.subplots(figsize=(5.2, 2.65))
    im = ax.imshow(norm, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["EF-MAE", "EDV-MAE", "ESV-MAE", "Cov.", "Width"])
    ax.set_yticks(np.arange(len(sources)))
    ax.set_yticklabels(sources["Source"])

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color=COLORS["black"])

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Relative worse score")
    style_axis(ax, grid=False)
    fig.tight_layout()
    save_fig(fig, "fig5d_source_wise_reliability_heatmap")

    # Combined
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.10))

    ax = axes[0, 0]
    ax.plot(rejection["Reject"], rejection["EF_MAE"], marker="o", lw=1.6, color=COLORS["blue"])
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("Retained EF-MAE (%)")
    ax.set_xticks([0, 10, 20, 30])
    style_axis(ax)

    ax = axes[0, 1]
    ax.plot(rejection["Reject"], rejection["HFrEF_miss"], marker="o", lw=1.6, color=COLORS["red"])
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("HFrEF miss rate (%)")
    ax.set_xticks([0, 10, 20, 30])
    style_axis(ax)

    ax = axes[1, 0]
    y = np.arange(len(sources))
    ax.barh(y, sources["Prop"], color=COLORS["green"], alpha=0.75)
    ax.set_yticks(y)
    ax.set_yticklabels(sources["Source"])
    ax.invert_yaxis()
    ax.set_xlabel("Proportion of test cases (%)")
    style_axis(ax)

    ax = axes[1, 1]
    im = ax.imshow(norm, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["EF-MAE", "EDV-MAE", "ESV-MAE", "Cov.", "Width"])
    ax.set_yticks(np.arange(len(sources)))
    ax.set_yticklabels(sources["Source"])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.2)
    style_axis(ax, grid=False)

    fig.tight_layout()
    save_fig(fig, "fig5_reliability_combined")


# ============================================================
# Fig. 6: Endpoint temporal evidence
# ============================================================

def collect_temporal_arrays(df):
    vols, eds, ess = [], [], []
    for _, row in df.iterrows():
        v = parse_vector(row.get("volume_curve_json", ""))
        ed = parse_vector(row.get("ed_weights_json", ""))
        es = parse_vector(row.get("es_weights_json", ""))
        if v is None or ed is None or es is None:
            continue
        vols.append(normalize01(resample(v, 64)))
        eds.append(normalize01(resample(ed, 64)))
        ess.append(normalize01(resample(es, 64)))
    return np.asarray(vols), np.asarray(eds), np.asarray(ess)


def centered_profile(df, center_col, weight_col, radius=16, n_points=64):
    offsets = np.arange(-radius, radius + 1)
    weights = []

    for _, row in df.iterrows():
        weight = parse_vector(row.get(weight_col, ""))
        if weight is None:
            continue
        weight = normalize01(resample(weight, n_points))

        cval = pd.to_numeric(row.get(center_col, np.nan), errors="coerce")
        if not np.isfinite(cval):
            continue
        center = int(np.clip(round(cval), 0, n_points - 1))

        wp = []
        for off in offsets:
            j = center + off
            wp.append(weight[j] if 0 <= j < n_points else np.nan)
        weights.append(wp)

    if len(weights) == 0:
        return offsets, None
    return offsets, np.asarray(weights)


def make_fig6_all(df):
    vols, eds, ess = collect_temporal_arrays(df)
    x = np.linspace(0, 1, 64)

    # a
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    m, ci = ci95(vols, axis=0)
    ax.plot(x, m, color=COLORS["blue"], lw=1.7)
    ax.fill_between(x, m - ci, m + ci, color=COLORS["blue"], alpha=0.18, linewidth=0)
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Normalized volume evidence")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig6a_volume_evidence_curve")

    # b
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    med, cied = ci95(eds, axis=0)
    mes, cies = ci95(ess, axis=0)
    ax.plot(x, med, color=COLORS["orange"], lw=1.7, label="ED weight")
    ax.plot(x, mes, color=COLORS["green"], lw=1.7, label="ES weight")
    ax.fill_between(x, med - cied, med + cied, color=COLORS["orange"], alpha=0.12, linewidth=0)
    ax.fill_between(x, mes - cies, mes + cies, color=COLORS["green"], alpha=0.12, linewidth=0)
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Normalized endpoint weight")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig6b_ed_es_soft_weights")

    # c heatmap
    fig, ax = plt.subplots(figsize=(3.65, 2.75))
    n_show = min(160, len(eds))
    if n_show > 0:
        ed_peak = np.nanargmax(eds, axis=1)
        order = np.argsort(ed_peak)
        if len(order) > n_show:
            order = order[np.linspace(0, len(order) - 1, n_show).astype(int)]
        hm = eds[order] - ess[order]
        im = ax.imshow(hm, cmap=CMAP_ED_ES, aspect="auto", vmin=-1, vmax=1, extent=[0, 1, n_show, 0])
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label("ED − ES weight")
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Sorted test cases")
    style_axis(ax, grid=False)
    fig.tight_layout()
    save_fig(fig, "fig6c_endpoint_weight_heatmap")

    # d endpoint-centered profile
    offsets_ed, w_ed = centered_profile(df, "gt_ed_index", "ed_weights_json")
    offsets_es, w_es = centered_profile(df, "gt_es_index", "es_weights_json")

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    if w_ed is not None:
        m, ci = ci95(w_ed, axis=0)
        ax.plot(offsets_ed, m, color=COLORS["orange"], lw=1.7, label="ED")
        ax.fill_between(offsets_ed, m - ci, m + ci, color=COLORS["orange"], alpha=0.12, linewidth=0)
    if w_es is not None:
        m, ci = ci95(w_es, axis=0)
        ax.plot(offsets_es, m, color=COLORS["green"], lw=1.7, label="ES")
        ax.fill_between(offsets_es, m - ci, m + ci, color=COLORS["green"], alpha=0.12, linewidth=0)
    ax.axvline(0, color=COLORS["gray"], lw=0.8, ls="--")
    ax.set_xlabel("Token offset from annotated endpoint")
    ax.set_ylabel("Normalized endpoint weight")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig6d_endpoint_centered_profile")

    # combined
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.10))

    ax = axes[0, 0]
    m, ci = ci95(vols, axis=0)
    ax.plot(x, m, color=COLORS["blue"], lw=1.7)
    ax.fill_between(x, m - ci, m + ci, color=COLORS["blue"], alpha=0.18, linewidth=0)
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Normalized volume evidence")
    style_axis(ax)

    ax = axes[0, 1]
    med, cied = ci95(eds, axis=0)
    mes, cies = ci95(ess, axis=0)
    ax.plot(x, med, color=COLORS["orange"], lw=1.7, label="ED")
    ax.plot(x, mes, color=COLORS["green"], lw=1.7, label="ES")
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Normalized endpoint weight")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)

    ax = axes[1, 0]
    n_show = min(160, len(eds))
    if n_show > 0:
        ed_peak = np.nanargmax(eds, axis=1)
        order = np.argsort(ed_peak)
        if len(order) > n_show:
            order = order[np.linspace(0, len(order) - 1, n_show).astype(int)]
        hm = eds[order] - ess[order]
        im = ax.imshow(hm, cmap=CMAP_ED_ES, aspect="auto", vmin=-1, vmax=1, extent=[0, 1, n_show, 0])
    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Sorted test cases")
    style_axis(ax, grid=False)

    ax = axes[1, 1]
    if w_ed is not None:
        m, ci = ci95(w_ed, axis=0)
        ax.plot(offsets_ed, m, color=COLORS["orange"], lw=1.7, label="ED")
    if w_es is not None:
        m, ci = ci95(w_es, axis=0)
        ax.plot(offsets_es, m, color=COLORS["green"], lw=1.7, label="ES")
    ax.axvline(0, color=COLORS["gray"], lw=0.8, ls="--")
    ax.set_xlabel("Token offset from annotated endpoint")
    ax.set_ylabel("Normalized endpoint weight")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)

    fig.tight_layout()
    save_fig(fig, "fig6_endpoint_temporal_combined")


# ============================================================
# Fig. 7: MIMIC external domain-shift analysis
# ============================================================

def load_mimic_metrics(root):
    point = safe_json(root / "metrics_all.json")
    zero = safe_json(root / "uq_mimic_zeroshot_alpha005_metrics.json")
    recal = safe_json(root / "uq_mimic_recal_alpha005_metrics.json")

    def pct(v):
        if not np.isfinite(v):
            return np.nan
        return v * 100 if v <= 1.5 else v

    return {
        "MAE_EF": float(get_metric(point, ["MAE_EF", "EF_MAE"], np.nan)),
        "zero_coverage": pct(float(get_metric(zero, ["coverage", "EF_interval_coverage"], np.nan))),
        "recal_coverage": pct(float(get_metric(recal, ["coverage", "EF_interval_coverage"], np.nan))),
        "zero_width": float(get_metric(zero, ["mean_width", "mean_EF_interval_width"], np.nan)),
        "recal_width": float(get_metric(recal, ["mean_width", "mean_EF_interval_width"], np.nan)),
    }


def make_fig7_all():
    a4c = load_mimic_metrics(MIMIC_A4C)
    bp = load_mimic_metrics(MIMIC_BP)
    labels = ["A4C", "BP"]
    rows = [a4c, bp]

    # a
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    vals = [r["MAE_EF"] for r in rows]
    ax.bar(np.arange(2), vals, color=[COLORS["blue"], COLORS["orange"]], alpha=0.75)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(labels)
    ax.set_ylabel("EF-MAE (%)")
    annotate_bars(ax, vals)
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig7a_mimic_ef_mae")

    # b
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    x = np.arange(2)
    w = 0.34
    z = [r["zero_coverage"] for r in rows]
    rc = [r["recal_coverage"] for r in rows]
    ax.bar(x - w / 2, z, width=w, color=COLORS["gray"], alpha=0.75, label="Zero-shot")
    ax.bar(x + w / 2, rc, width=w, color=COLORS["green"], alpha=0.75, label="Recalibrated")
    ax.axhline(95, color=COLORS["light_gray"], lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Coverage (%)")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig7b_mimic_coverage")

    # c
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    z = [r["zero_width"] for r in rows]
    rc = [r["recal_width"] for r in rows]
    ax.bar(x - w / 2, z, width=w, color=COLORS["gray"], alpha=0.75, label="Zero-shot")
    ax.bar(x + w / 2, rc, width=w, color=COLORS["green"], alpha=0.75, label="Recalibrated")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean EF interval width")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig7c_mimic_interval_width")

    # d
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    pred_file = MIMIC_A4C / "predictions_external_test80.csv"
    if pred_file.exists():
        df = pd.read_csv(pred_file)
        for gt_col, pred_col, label, color in [
            ("gt_edv", "pred_edv", "EDV", COLORS["blue"]),
            ("gt_esv", "pred_esv", "ESV", COLORS["orange"]),
        ]:
            if gt_col in df.columns and pred_col in df.columns:
                gt = pd.to_numeric(df[gt_col], errors="coerce").to_numpy(float)
                pr = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(float)
                valid = np.isfinite(gt) & np.isfinite(pr)
                ax.scatter(gt[valid], pr[valid], s=6, alpha=0.32, color=color, edgecolors="none", label=label)
        maxv = 1
        for c in ["gt_edv", "pred_edv", "gt_esv", "pred_esv"]:
            if c in df.columns:
                maxv = max(maxv, np.nanmax(pd.to_numeric(df[c], errors="coerce")))
        ax.plot([0, maxv], [0, maxv], color=COLORS["black"], lw=1.0)
        ax.set_xlim(0, maxv * 1.02)
        ax.set_ylim(0, maxv * 1.02)
    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")
    safe_inside_legend(ax, loc="upper right")
    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig7d_mimic_volume_calibration")

    # combined
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.10))
    # 简洁起见，合图直接复用主要绘图逻辑，不放 panel label
    plt.close(fig)
    print("[INFO] MIMIC combined figure is intentionally not regenerated here; use single panels for manual composition.")


# ============================================================
# Main
# ============================================================

def main():
    ensure_dir(OUT_DIR)

    if not PRED_TEST.exists():
        raise FileNotFoundError(f"Missing predictions file: {PRED_TEST}")

    df = pd.read_csv(PRED_TEST)

    print("[1] Fig. 2 point-estimation panels and combined")
    fig2a_ef_scatter(df)
    fig2b_bland_altman(df)
    fig2c_volume_scatter(df)
    fig2d_ef_error_distribution(df)
    make_fig2_combined(df)

    print("[2] Fig. 3 structural ablation panels, heatmap and combined")
    make_fig3_all()

    print("[3] Fig. 4 calibration panels and combined")
    make_fig4_all()

    print("[4] Fig. 5 reliability panels, heatmap and combined")
    make_fig5_all()

    print("[5] Fig. 6 endpoint temporal panels, heatmap and combined")
    make_fig6_all(df)

    print("[6] Fig. 7 MIMIC panels")
    make_fig7_all()

    print("\nSaved to:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()
