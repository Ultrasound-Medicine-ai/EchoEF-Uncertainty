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
NESTED_A005 = Path(f"outputs/{RUN}/uq_nested/nested_conformal_alpha050.csv")
OUT_DIR = Path(f"outputs/{RUN}/paper_selected_figs_ieee_final_v3")


# ============================================================
# IEEE-style low-saturation colors
# ============================================================

COLORS = {
    "blue": "#8FAAC2",
    "blue_dark": "#5D7895",
    "orange": "#E4BE6F",
    "red": "#D99A9C",
    "green": "#99BD9E",
    "purple": "#A99BC9",
    "teal": "#89B8B1",
    "gray": "#7A7A7A",
    "light_gray": "#D8D8D8",
    "black": "#333333",
    "white": "#FFFFFF",
}

CMAP_HEAT = LinearSegmentedColormap.from_list(
    "ieee_heat",
    ["#F8F8F8", "#DDEAF3", "#BCD9C3", "#E5C879", "#D99A9C"]
)

CMAP_ED_ES = LinearSegmentedColormap.from_list(
    "ed_es_weight",
    ["#8AB58B", "#FFFFFF", "#DDAA4A"]
)


# ============================================================
# Global style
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
# Common helpers
# ============================================================

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name: str):
    ensure_dir(OUT_DIR)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style_axis(ax, grid=True):
    if grid:
        ax.grid(True, linestyle="--", alpha=0.25)

    for side in ["left", "right", "top", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.75)
        ax.spines[side].set_color(COLORS["black"])

    ax.tick_params(direction="out", length=3.0, width=0.75, colors=COLORS["black"])
    ax.set_axisbelow(True)


def legend_inside_upper_right(ax, ncol=1):
    ax.legend(
        loc="upper right",
        frameon=True,
        fancybox=False,
        framealpha=0.95,
        edgecolor="#BFBFBF",
        facecolor="white",
        borderpad=0.30,
        handlelength=1.55,
        handletextpad=0.45,
        ncol=ncol,
    )


def add_panel_caption(ax, text: str, y=-0.34):
    ax.text(
        0.5, y, text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        color=COLORS["black"],
    )


def annotate_bars(ax, values, fmt="{:.2f}", offset_ratio=0.025):
    vals = np.asarray(values, dtype=float)
    ymax = np.nanmax(vals) if len(vals) else 1.0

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


# ============================================================
# Data
# ============================================================

def structural_ablation_data():
    return pd.DataFrame([
        {
            "Model": "Pooled only",
            "Short": "Pooled\nonly",
            "EDV": 15.83,
            "ESV": 8.69,
            "SV": 9.30,
            "EF": 4.41,
            "EFAcc": 86.05,
            "HFrEF": 36.25,
            "B2N": 51.20,
        },
        {
            "Model": "Curve only",
            "Short": "Curve\nonly",
            "EDV": 15.74,
            "ESV": 8.46,
            "SV": 9.54,
            "EF": 4.45,
            "EFAcc": 85.89,
            "HFrEF": 38.75,
            "B2N": 56.80,
        },
        {
            "Model": "Endpoint only",
            "Short": "Endpoint\nonly",
            "EDV": 16.19,
            "ESV": 8.95,
            "SV": 9.57,
            "EF": 4.49,
            "EFAcc": 85.34,
            "HFrEF": 38.13,
            "B2N": 53.60,
        },
        {
            "Model": "Full fusion",
            "Short": "Full\nfusion",
            "EDV": 15.44,
            "ESV": 8.37,
            "SV": 9.14,
            "EF": 4.30,
            "EFAcc": 86.76,
            "HFrEF": 30.63,
            "B2N": 49.60,
        },
    ])


def reliability_source_data():
    return pd.DataFrame({
        "Source": [
            "Consistency",
            "Clip\nsampling",
            "GP\ndynamic",
            "Large\nvolume",
            "Branch\ndisagreement",
        ],
        "Prop": [47.02, 44.98, 3.45, 2.35, 2.19],
        "EF_MAE": [3.56, 5.05, 3.42, 4.46, 5.88],
        "EDV_MAE": [13.34, 16.51, 15.55, 38.30, 13.64],
        "ESV_MAE": [6.25, 9.55, 6.60, 31.05, 7.75],
        "Coverage": [93.33, 93.21, 93.18, 93.33, 89.29],
        "Width": [17.46, 24.31, 17.82, 22.98, 29.89],
    })


# ============================================================
# Fig. 2: point estimation, individual panels
# ============================================================

def make_fig2a_ef_scatter(df):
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
    save_fig(fig, "fig2a_ef_scatter")


def make_fig2b_bland_altman(df):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)

    mean_ef = 0.5 * (gt + pred)
    diff = pred - gt
    valid = np.isfinite(mean_ef) & np.isfinite(diff)

    bias = np.nanmean(diff[valid])
    sd = np.nanstd(diff[valid])

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.scatter(mean_ef[valid], diff[valid], s=6, alpha=0.35, color=COLORS["green"], edgecolors="none")

    ax.axhline(bias, color=COLORS["black"], lw=0.9)
    ax.axhline(bias + 1.96 * sd, color=COLORS["red"], lw=0.9, ls="--")
    ax.axhline(bias - 1.96 * sd, color=COLORS["red"], lw=0.9, ls="--")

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
    save_fig(fig, "fig2b_bland_altman")


def make_fig2c_volume_scatter(df, with_legend=True):
    gt_edv = pd.to_numeric(df["gt_edv"], errors="coerce").to_numpy(float)
    pred_edv = pd.to_numeric(df["pred_edv"], errors="coerce").to_numpy(float)
    gt_esv = pd.to_numeric(df["gt_esv"], errors="coerce").to_numpy(float)
    pred_esv = pd.to_numeric(df["pred_esv"], errors="coerce").to_numpy(float)

    v_edv = np.isfinite(gt_edv) & np.isfinite(pred_edv)
    v_esv = np.isfinite(gt_esv) & np.isfinite(pred_esv)

    fig, ax = plt.subplots(figsize=(3.45, 2.55))

    ax.scatter(gt_edv[v_edv], pred_edv[v_edv], s=6, alpha=0.35, color=COLORS["blue"], label="EDV", edgecolors="none")
    ax.scatter(gt_esv[v_esv], pred_esv[v_esv], s=6, alpha=0.35, color=COLORS["orange"], label="ESV", edgecolors="none")

    maxv = np.nanmax([
        gt_edv[v_edv].max(),
        pred_edv[v_edv].max(),
        gt_esv[v_esv].max(),
        pred_esv[v_esv].max(),
    ])

    ax.plot([0, maxv], [0, maxv], color=COLORS["black"], lw=1.0)

    ax.set_xlim(0, maxv * 1.02)
    ax.set_ylim(0, maxv * 1.02)

    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")

    if with_legend:
        legend_inside_upper_right(ax)

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig2c_volume_scatter")


def make_fig2d_ef_group_error(df):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)
    err = np.abs(pred - gt)

    labels = ["EF < 40", "EF 40–50", "EF ≥ 50"]
    masks = [gt < 40, (gt >= 40) & (gt < 50), gt >= 50]
    data = [err[m & np.isfinite(err)] for m in masks]
    colors = [COLORS["red"], COLORS["orange"], COLORS["blue"]]

    fig, ax = plt.subplots(figsize=(3.45, 2.55))

    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False, widths=0.55)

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
    save_fig(fig, "fig2d_ef_group_error")


def make_fig2_point_estimation_combined(df):
    gt = pd.to_numeric(df["gt_ef"], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df["pred_ef"], errors="coerce").to_numpy(float)
    valid = np.isfinite(gt) & np.isfinite(pred)

    gt_edv = pd.to_numeric(df["gt_edv"], errors="coerce").to_numpy(float)
    pred_edv = pd.to_numeric(df["pred_edv"], errors="coerce").to_numpy(float)
    gt_esv = pd.to_numeric(df["gt_esv"], errors="coerce").to_numpy(float)
    pred_esv = pd.to_numeric(df["pred_esv"], errors="coerce").to_numpy(float)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.55))
    axes = axes.reshape(-1)

    # (a)
    ax = axes[0]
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
            ha="right", va="top", fontsize=7, color=COLORS["black"])
    style_axis(ax)
    add_panel_caption(ax, "(a) EF estimation", y=-0.34)

    # (b)
    ax = axes[1]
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
            ha="right", va="top", fontsize=7, color=COLORS["black"])
    ax.set_xlabel("Mean EF (%)")
    ax.set_ylabel("Predicted − reference EF (%)")
    style_axis(ax)
    add_panel_caption(ax, "(b) Bland–Altman analysis", y=-0.34)

    # (c)
    ax = axes[2]
    v_edv = np.isfinite(gt_edv) & np.isfinite(pred_edv)
    v_esv = np.isfinite(gt_esv) & np.isfinite(pred_esv)

    ax.scatter(gt_edv[v_edv], pred_edv[v_edv], s=5, alpha=0.35, color=COLORS["blue"], edgecolors="none")
    ax.scatter(gt_esv[v_esv], pred_esv[v_esv], s=5, alpha=0.35, color=COLORS["orange"], edgecolors="none")

    maxv = np.nanmax([
        gt_edv[v_edv].max(),
        pred_edv[v_edv].max(),
        gt_esv[v_esv].max(),
        pred_esv[v_esv].max(),
    ])

    ax.plot([0, maxv], [0, maxv], color=COLORS["black"], lw=1.0)
    ax.set_xlim(0, maxv * 1.02)
    ax.set_ylim(0, maxv * 1.02)
    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")
    style_axis(ax)
    add_panel_caption(ax, "(c) EDV/ESV estimation", y=-0.34)

    # (d)
    ax = axes[3]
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
    add_panel_caption(ax, "(d) EF-group error", y=-0.34)

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        top=0.97,
        bottom=0.10,
        wspace=0.34,
        hspace=0.78,
    )

    save_fig(fig, "fig2_point_estimation_combined")


# ============================================================
# Fig. 3: structural ablation
# ============================================================

def make_fig3a_structural_ablation_multimetric():
    df = structural_ablation_data()

    fig, ax = plt.subplots(figsize=(5.20, 3.05))

    x = np.arange(len(df))
    width = 0.18

    metrics = ["EDV", "ESV", "SV", "EF"]
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"]]

    for j, m in enumerate(metrics):
        ax.bar(
            x + (j - 1.5) * width,
            df[m],
            width=width,
            color=colors[j],
            alpha=0.78,
            label=m,
            edgecolor="none",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(df["Short"])
    ax.set_ylabel("MAE")
    ax.set_xlabel("Measurement-head variant")

    # Make upper-right free enough for legend.
    ax.set_ylim(0, 22)

    legend_inside_upper_right(ax, ncol=1)
    style_axis(ax)

    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.24, top=0.96)
    save_fig(fig, "fig3a_structural_ablation_multimetric")


def make_fig3_structural_ablation_heatmap():
    df = structural_ablation_data()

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

    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    im = ax.imshow(norm, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(display)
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


# ============================================================
# Fig. 4: interval / threshold / nested
# ============================================================

def make_fig4b_interval_width_distribution():
    width_values = None

    if NESTED_A005.exists():
        nd = pd.read_csv(NESTED_A005)
        if "nested_interval_width" in nd.columns:
            width_values = pd.to_numeric(nd["nested_interval_width"], errors="coerce").dropna().to_numpy()

    fig, ax = plt.subplots(figsize=(3.45, 2.55))

    if width_values is not None and len(width_values) > 0:
        ax.hist(
            width_values,
            bins=36,
            color=COLORS["blue"],
            alpha=0.72,
            edgecolor="white",
            linewidth=0.4,
        )
        ax.axvline(np.nanmean(width_values), color=COLORS["red"], lw=1.0)
        ax.text(
            0.97, 0.95,
            f"Mean = {np.nanmean(width_values):.1f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
            color=COLORS["black"],
        )

    ax.set_xlabel("EF interval width")
    ax.set_ylabel("Number of cases")

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig4b_interval_width_distribution")


def make_fig4c_actionable_deferred():
    thresholds = ["EF 40%", "EF 50%"]
    actionable = np.array([987, 694])
    deferred = np.array([289, 582])
    total = actionable + deferred

    action_pct = actionable / total * 100
    defer_pct = deferred / total * 100

    fig, ax = plt.subplots(figsize=(3.65, 2.55))
    x = np.arange(len(thresholds))

    ax.bar(x, action_pct, color=COLORS["green"], alpha=0.78, label="Actionable")
    ax.bar(x, defer_pct, bottom=action_pct, color=COLORS["light_gray"], alpha=0.95, label="Deferred")

    for i in range(len(x)):
        ax.text(i, action_pct[i] / 2, f"{action_pct[i]:.1f}%", ha="center", va="center", fontsize=7)
        ax.text(i, action_pct[i] + defer_pct[i] / 2, f"{defer_pct[i]:.1f}%", ha="center", va="center", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(thresholds)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Cases (%)")
    ax.set_xlabel("Clinical EF threshold")

    legend_inside_upper_right(ax)
    style_axis(ax)

    fig.tight_layout()
    save_fig(fig, "fig4c_actionable_deferred")


def make_fig4d_nested_group_coverage():
    groups = ["Low EF", "Mid EF", "Preserved"]
    nested_005 = [90.63, 90.40, 96.57]
    nested_010 = [83.75, 83.20, 91.93]

    fig, ax = plt.subplots(figsize=(4.10, 2.55))
    x = np.arange(len(groups))
    w = 0.34

    ax.bar(x - w / 2, nested_005, width=w, color=COLORS["blue"], alpha=0.78, label="α = 0.05")
    ax.bar(x + w / 2, nested_010, width=w, color=COLORS["orange"], alpha=0.78, label="α = 0.10")

    ax.axhline(95, color=COLORS["gray"], lw=0.8, ls="--")
    ax.axhline(90, color=COLORS["light_gray"], lw=0.8, ls="--")

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Nested coverage (%)")
    ax.set_xlabel("Reference EF group")
    ax.set_ylim(78, 100)

    legend_inside_upper_right(ax)
    style_axis(ax)

    fig.tight_layout()
    save_fig(fig, "fig4d_nested_group_coverage")


# ============================================================
# Fig. 5: reliability, individual + combined
# ============================================================

def make_fig5a_rejection_ef_mae():
    rejection = pd.DataFrame({
        "Reject": [0, 10, 20, 30],
        "EF_MAE": [4.30, 3.99, 3.79, 3.62],
    })

    fig, ax = plt.subplots(figsize=(3.45, 2.55))

    ax.plot(rejection["Reject"], rejection["EF_MAE"], marker="o", lw=1.6, color=COLORS["blue"])
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("Retained EF-MAE (%)")
    ax.set_xticks([0, 10, 20, 30])

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig5a_rejection_ef_mae")


def make_fig5b_rejection_hfref_miss():
    rejection = pd.DataFrame({
        "Reject": [0, 10, 20, 30],
        "HFrEF_miss": [30.63, 23.73, 21.05, 13.04],
    })

    fig, ax = plt.subplots(figsize=(3.45, 2.55))

    ax.plot(rejection["Reject"], rejection["HFrEF_miss"], marker="o", lw=1.6, color=COLORS["red"])
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("HFrEF miss rate (%)")
    ax.set_xticks([0, 10, 20, 30])

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig5b_rejection_hfref_miss")


def make_fig5c_source_distribution():
    sources = reliability_source_data()

    fig, ax = plt.subplots(figsize=(3.55, 2.65))
    y = np.arange(len(sources))

    ax.barh(y, sources["Prop"], color=COLORS["green"], alpha=0.78)
    ax.set_yticks(y)
    ax.set_yticklabels(sources["Source"])
    ax.invert_yaxis()
    ax.set_xlabel("Proportion of test cases (%)")
    ax.set_ylabel("Dominant source")

    for i, v in enumerate(sources["Prop"]):
        ax.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=7)

    style_axis(ax)
    fig.tight_layout()
    save_fig(fig, "fig5c_uncertainty_source_distribution")


def make_fig5d_source_heatmap():
    sources = reliability_source_data()

    metrics = ["EF_MAE", "EDV_MAE", "ESV_MAE", "Coverage", "Width"]
    display = ["EF-MAE", "EDV-MAE", "ESV-MAE", "Cov.", "Width"]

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

    fig, ax = plt.subplots(figsize=(4.25, 2.70))
    im = ax.imshow(norm, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(display)
    ax.set_yticks(np.arange(len(sources)))
    ax.set_yticklabels(sources["Source"])

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.3, color=COLORS["black"])

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Relative worse score")

    style_axis(ax, grid=False)
    fig.tight_layout()
    save_fig(fig, "fig5d_source_wise_reliability_heatmap")


def make_fig5_reliability_combined():
    rejection = pd.DataFrame({
        "Reject": [0, 10, 20, 30],
        "EF_MAE": [4.30, 3.99, 3.79, 3.62],
        "HFrEF_miss": [30.63, 23.73, 21.05, 13.04],
    })

    sources = reliability_source_data()

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.60))
    axes = axes.reshape(-1)

    # (a)
    ax = axes[0]
    ax.plot(rejection["Reject"], rejection["EF_MAE"], marker="o", lw=1.6, color=COLORS["blue"])
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("Retained EF-MAE (%)")
    ax.set_xticks([0, 10, 20, 30])
    style_axis(ax)
    add_panel_caption(ax, "(a) EF-MAE after rejection", y=-0.34)

    # (b)
    ax = axes[1]
    ax.plot(rejection["Reject"], rejection["HFrEF_miss"], marker="o", lw=1.6, color=COLORS["red"])
    ax.set_xlabel("Rejected most-uncertain cases (%)")
    ax.set_ylabel("HFrEF miss rate (%)")
    ax.set_xticks([0, 10, 20, 30])
    style_axis(ax)
    add_panel_caption(ax, "(b) HFrEF miss after rejection", y=-0.34)

    # (c)
    ax = axes[2]
    y = np.arange(len(sources))
    ax.barh(y, sources["Prop"], color=COLORS["green"], alpha=0.78)
    ax.set_yticks(y)
    ax.set_yticklabels(sources["Source"])
    ax.invert_yaxis()
    ax.set_xlabel("Proportion of test cases (%)")
    ax.set_ylabel("Dominant source")
    for i, v in enumerate(sources["Prop"]):
        ax.text(v + 0.8, i, f"{v:.1f}", va="center", fontsize=7)
    style_axis(ax)
    add_panel_caption(ax, "(c) Dominant uncertainty source", y=-0.39)

    # (d)
    ax = axes[3]
    metrics = ["EF_MAE", "EDV_MAE", "ESV_MAE", "Coverage", "Width"]
    display = ["EF-MAE", "EDV-MAE", "ESV-MAE", "Cov.", "Width"]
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

    im = ax.imshow(norm, cmap=CMAP_HEAT, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(display)
    ax.set_yticks(np.arange(len(sources)))
    ax.set_yticklabels(sources["Source"])

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.1, color=COLORS["black"])

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Relative worse score")

    style_axis(ax, grid=False)
    add_panel_caption(ax, "(d) Source-wise reliability heatmap", y=-0.39)

    fig.subplots_adjust(
        left=0.10,
        right=0.96,
        top=0.97,
        bottom=0.11,
        wspace=0.46,
        hspace=0.82,
    )

    save_fig(fig, "fig5_reliability_combined")


# ============================================================
# Fig. 6c: endpoint heatmap
# ============================================================

def collect_temporal_arrays(df):
    eds, ess = [], []

    for _, row in df.iterrows():
        ed = parse_vector(row.get("ed_weights_json", ""))
        es = parse_vector(row.get("es_weights_json", ""))

        if ed is None or es is None:
            continue

        eds.append(normalize01(resample(ed, 64)))
        ess.append(normalize01(resample(es, 64)))

    return np.asarray(eds), np.asarray(ess)


def make_fig6c_endpoint_weight_heatmap(df):
    eds, ess = collect_temporal_arrays(df)

    fig, ax = plt.subplots(figsize=(3.85, 2.85))

    n_show = min(160, len(eds))

    if n_show > 0:
        ed_peak = np.nanargmax(eds, axis=1)
        order = np.argsort(ed_peak)

        if len(order) > n_show:
            order = order[np.linspace(0, len(order) - 1, n_show).astype(int)]

        hm = eds[order] - ess[order]

        im = ax.imshow(
            hm,
            cmap=CMAP_ED_ES,
            aspect="auto",
            vmin=-1,
            vmax=1,
            extent=[0, 1, n_show, 0],
        )

        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label("ED − ES weight")

    ax.set_xlabel("Normalized temporal index")
    ax.set_ylabel("Sorted test cases")

    style_axis(ax, grid=False)
    fig.tight_layout()
    save_fig(fig, "fig6c_endpoint_weight_heatmap")


# ============================================================
# Main
# ============================================================

def main():
    ensure_dir(OUT_DIR)

    if not PRED_TEST.exists():
        raise FileNotFoundError(f"Missing predictions file: {PRED_TEST}")

    df = pd.read_csv(PRED_TEST)

    print("[1] Fig. 2 panels and combined")
    make_fig2a_ef_scatter(df)
    make_fig2b_bland_altman(df)
    make_fig2c_volume_scatter(df)
    make_fig2d_ef_group_error(df)
    make_fig2_point_estimation_combined(df)

    print("[2] Fig. 3 structural ablation")
    make_fig3a_structural_ablation_multimetric()
    make_fig3_structural_ablation_heatmap()

    print("[3] Fig. 4 calibration / threshold")
    make_fig4b_interval_width_distribution()
    make_fig4c_actionable_deferred()
    make_fig4d_nested_group_coverage()

    print("[4] Fig. 5 reliability panels and combined")
    make_fig5a_rejection_ef_mae()
    make_fig5b_rejection_hfref_miss()
    make_fig5c_source_distribution()
    make_fig5d_source_heatmap()
    make_fig5_reliability_combined()

    print("[5] Fig. 6 endpoint heatmap")
    make_fig6c_endpoint_weight_heatmap(df)

    print("\nSaved selected figures to:")
    print(OUT_DIR)


if __name__ == "__main__":
    main()
