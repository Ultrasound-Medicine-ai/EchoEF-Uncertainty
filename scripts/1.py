import argparse
import ast
import json
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PALETTE = {
    "blue": "#4E79A7",
    "orange": "#D9A441",
    "green": "#72A276",
    "red": "#C76E6E",
    "purple": "#9A7FB7",
    "gray": "#6E6E6E",
    "light_gray": "#D9D9D9",
    "black": "#222222",
}


def set_ieee_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "grid.linewidth": 0.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / name
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean_axis(ax):
    ax.grid(True, linestyle="--", alpha=0.45)
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    ax.tick_params(axis="both", length=3, width=0.8)


def wrap_label(s, width=12):
    return "\n".join(textwrap.wrap(str(s), width=width))


def read_csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


def find_col(df, candidates, required=True):
    if df is None:
        if required:
            raise RuntimeError("DataFrame is None.")
        return None

    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]

    if required:
        raise KeyError(f"Cannot find columns {candidates}. Available columns: {list(df.columns)}")
    return None


def arr(df, candidates, required=True):
    c = find_col(df, candidates, required=required)
    if c is None:
        return None
    return pd.to_numeric(df[c], errors="coerce").to_numpy(float)


def mae(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return float(np.mean(np.abs(y[m] - p[m])))


def corr(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 3:
        return np.nan
    return float(np.corrcoef(y[m], p[m])[0, 1])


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
    y = y - np.nanmin(y)
    m = np.nanmax(y)
    return y / m if m > 0 else y


def softmax_curve(y, temperature=0.5):
    y = np.asarray(y, dtype=float)
    y = y - np.nanmean(y)
    s = np.nanstd(y)
    if s > 1e-8:
        y = y / s
    z = y / max(float(temperature), 1e-6)
    z = z - np.nanmax(z)
    e = np.exp(z)
    return e / max(e.sum(), 1e-12)


def mean_vector(df, col, n=64):
    if df is None or col not in df.columns:
        return None
    vals = []
    for v in df[col]:
        a = parse_vector(v)
        if a is not None:
            vals.append(resample(a, n))
    if not vals:
        return None
    return np.nanmean(np.vstack(vals), axis=0)


def detect_interval(df, prefix="u2"):
    if df is None:
        return None, None

    candidates = [
        (f"{prefix}_lower", f"{prefix}_upper"),
        (f"{prefix.upper()}_lower", f"{prefix.upper()}_upper"),
        (f"ef_{prefix}_lower", f"ef_{prefix}_upper"),
        (f"{prefix}_ef_lower", f"{prefix}_ef_upper"),
        ("lower", "upper"),
    ]
    lower = {c.lower(): c for c in df.columns}

    for l, u in candidates:
        if l in df.columns and u in df.columns:
            return l, u
        if l.lower() in lower and u.lower() in lower:
            return lower[l.lower()], lower[u.lower()]
    return None, None


def triage(gt, lower, upper, tau):
    below = upper < tau
    above = lower >= tau
    actionable = below | above
    defer = 1 - np.mean(actionable)
    if actionable.sum() == 0:
        return np.nan, defer
    gt_high = gt >= tau
    pred_high = above
    acc = np.mean((pred_high == gt_high)[actionable])
    return float(acc), float(defer)


def latex_table(df, caption, label, columnwidth=True):
    body = df.to_latex(index=False, escape=False)
    lines = []
    lines.append("\\begin{table}[!t]")
    lines.append("\\centering")
    lines.append("\\caption{" + caption + "}")
    lines.append("\\label{" + label + "}")
    lines.append("\\scriptsize")
    lines.append("\\setlength{\\tabcolsep}{3pt}")
    if columnwidth:
        lines.append("\\resizebox{\\columnwidth}{!}{%")
        lines.append(body)
        lines.append("}")
    else:
        lines.append(body)
    lines.append("\\end{table}")
    return "\n".join(lines)


def build_tables(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    table1 = pd.DataFrame({
        "Metric": ["EDV-MAE", "ESV-MAE", "SV-MAE", "EF-MAE",
                   "EF < 40 MAE", "EF 40--50 MAE", "EF $\\geq$ 50 MAE",
                   "EF bucket acc.", "HFrEF miss", "Borderline-to-normal"],
        "Val.": [14.98, 8.17, 8.87, 4.10, 6.87, 5.49, 3.49, 86.26, 32.05, 49.62],
        "Test": [15.44, 8.37, 9.14, 4.30, 7.24, 5.35, 3.69, 86.76, 30.63, 49.60],
    })

    table2 = pd.DataFrame({
        "Method": ["0.10 U0", "0.10 U1", "0.10 U2", "0.05 U0", "0.05 U1", "0.05 U2"],
        "Cov.": [89.97, 87.85, 87.07, 94.36, 95.14, 93.18],
        "Width": [18.05, 17.20, 16.68, 22.48, 22.25, 20.96],
        "Low": [71.25, 78.75, 79.38, 78.13, 89.38, 86.88],
        "Mid": [82.40, 84.80, 83.20, 91.20, 90.40, 88.00],
        "Pres.": [93.95, 89.71, 88.80, 97.38, 96.67, 94.85],
    })

    table3 = pd.DataFrame({
        "Threshold": ["40%", "50%"],
        "Def.": [22.65, 45.61],
        "Act. Acc.": [98.99, 98.99],
        "95% CI": ["[98.34, 99.59]", "[98.20, 99.71]"],
    })

    table4 = pd.DataFrame({
        "Method": ["U0", "U2", "Leave-one-out"],
        "Cov.": ["94.28", "93.18", "93.89--94.44"],
        "Width": ["22.44", "20.96", "21.24--21.58"],
        "T40 Acc.": ["98.94", "98.99", "99.02--99.03"],
        "T40 Def.": ["18.73", "22.65", "19.44--20.38"],
        "T50 Acc.": ["99.25", "98.99", "99.20--99.68"],
        "T50 Def.": ["58.31", "45.61", "49.45--51.88"],
        "R20": ["4.34", "3.79", "3.82--3.92"],
    })

    table5 = pd.DataFrame({
        "Reject": [0, 10, 20, 30],
        "EF-MAE": [4.30, 3.99, 3.79, 3.62],
        "HFrEF miss": [30.63, 23.73, 21.05, 13.04],
        "B-to-N": [49.60, 54.84, 66.67, 71.88],
    })

    table6 = pd.DataFrame({
        "Source": ["Measurement-consistency", "Clip-sampling", "GP dynamic", "Large-volume", "Branch disagreement"],
        "n": [600, 574, 44, 30, 28],
        "Prop.": [47.02, 44.98, 3.45, 2.35, 2.19],
        "EF-MAE": [3.56, 5.05, 3.42, 4.46, 5.88],
        "EDV-MAE": [13.34, 16.51, 15.55, 38.30, 13.64],
        "ESV-MAE": [6.25, 9.55, 6.60, 31.05, 7.75],
        "Cov.": [93.33, 93.21, 93.18, 93.33, 89.29],
        "Width": [17.46, 24.31, 17.82, 22.98, 29.89],
    })

    table7 = pd.DataFrame({
        "Evidence": ["ED around ED", "ES around ES"],
        "Endpoint": [0.124, 0.197],
        "Off-center": [0.076, 0.140],
        "Increase": [63.3, 41.5],
        "95% CI": ["[47.2, 80.7]", "[32.1, 50.8]"],
    })

    table8a = pd.DataFrame({
        "Label": ["A4C", "A4C", "BP", "BP"],
        "Setting": ["Zero-shot", "Recal.", "Zero-shot", "Recal."],
        "n": [1064, 851, 1022, 818],
        "EF-MAE": [8.83, 8.85, 7.79, 7.81],
        "Cov.": [80.73, 93.18, 85.81, 94.87],
        "Width": [32.75, 49.49, 32.64, 49.35],
    })

    table8b = pd.DataFrame({
        "Label": ["A4C", "A4C", "BP", "BP"],
        "Setting": ["Zero-shot", "Recal.", "Zero-shot", "Recal."],
        "T40 Acc.": [98.60, 98.17, 98.40, 98.12],
        "T40 Def.": [33.08, 61.46, 32.88, 61.00],
        "T50 Acc.": [94.16, 96.23, 94.26, 96.15],
        "T50 Def.": [64.57, 93.77, 64.19, 93.64],
    })

    tables = {
        "table1_point_estimation_v2.csv": table1,
        "table2_interval_calibration_v2.csv": table2,
        "table3_threshold_triage_v2.csv": table3,
        "table4_u2_comparison_v2.csv": table4,
        "table5_rejection_v2.csv": table5,
        "table6_sourcewise_v2.csv": table6,
        "table7_endpoint_enrichment_v2.csv": table7,
        "table8a_mimic_interval_v2.csv": table8a,
        "table8b_mimic_triage_v2.csv": table8b,
    }

    for name, df in tables.items():
        df.to_csv(out_dir / name, index=False)

    tex = []
    tex.append(latex_table(table1, "Point-estimation performance on EchoNet-Dynamic.", "tab:point_estimation"))
    tex.append(latex_table(table2, "No-leak interval calibration on EchoNet-Dynamic TEST.", "tab:interval_calibration"))
    tex.append(latex_table(table3, "Threshold-based triage using U2 at $\\alpha=0.05$.", "tab:threshold_triage", columnwidth=False))
    tex.append(latex_table(table4, "Comparison between global conformal calibration and U2.", "tab:u2_comparison"))
    tex.append(latex_table(table5, "Uncertainty-guided rejection using U2.", "tab:rejection"))
    tex.append(latex_table(table6, "Source-wise error and interval reliability.", "tab:sourcewise"))
    tex.append(latex_table(table7, "Endpoint-centered temporal evidence enrichment.", "tab:endpoint_enrichment", columnwidth=False))
    tex.append(latex_table(table8a, "MIMIC external-domain interval calibration.", "tab:mimic_interval"))
    tex.append(latex_table(table8b, "MIMIC external-domain threshold triage.", "tab:mimic_triage"))

    (out_dir / "tables_latex_v2_clean.tex").write_text("\n\n".join(tex), encoding="utf-8")

    return table1, table2, table3, table4, table5, table6, table7, table8a, table8b


def make_point_figures(test_df, out_dir):
    if test_df is None:
        print("[SKIP] Point figures: missing predictions.csv")
        return

    gt_ef = arr(test_df, ["gt_ef", "EF", "ef", "LVEF"], required=False)
    pred_ef = arr(test_df, ["pred_ef", "ef_pred", "pred_EF"], required=False)
    gt_edv = arr(test_df, ["gt_edv", "EDV", "edv", "LVEDV"], required=False)
    pred_edv = arr(test_df, ["pred_edv", "edv_pred", "pred_EDV"], required=False)
    gt_esv = arr(test_df, ["gt_esv", "ESV", "esv", "LVESV"], required=False)
    pred_esv = arr(test_df, ["pred_esv", "esv_pred", "pred_ESV"], required=False)

    if gt_ef is None or pred_ef is None:
        print("[SKIP] Point figures: missing EF columns")
        return

    # ========== 修改1：统计标注移至右上角，右对齐 ==========
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.scatter(gt_ef, pred_ef, s=8, alpha=0.45, color=PALETTE["blue"], edgecolors="none", rasterized=True)
    lo, hi = np.nanpercentile(np.r_[gt_ef, pred_ef], [1, 99])
    ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["gray"], lw=1)
    ax.set_xlabel("Reference EF (%)")
    ax.set_ylabel("Predicted EF (%)")
    ax.text(0.96, 0.96, f"MAE = {mae(gt_ef, pred_ef):.2f}\nr = {corr(gt_ef, pred_ef):.2f}",
            transform=ax.transAxes, va="top", ha="right")
    clean_axis(ax)
    save(fig, out_dir, "fig2a_ef_scatter")

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    mean_ef = (gt_ef + pred_ef) / 2
    diff = pred_ef - gt_ef
    bias = np.nanmean(diff)
    sd = np.nanstd(diff)
    ax.scatter(mean_ef, diff, s=8, alpha=0.45, color=PALETTE["green"], edgecolors="none", rasterized=True)
    ax.axhline(bias, color=PALETTE["black"], lw=1)
    ax.axhline(bias + 1.96 * sd, color=PALETTE["red"], ls="--", lw=1)
    ax.axhline(bias - 1.96 * sd, color=PALETTE["red"], ls="--", lw=1)
    ax.set_xlabel("Mean EF (%)")
    ax.set_ylabel("Predicted - reference EF (%)")
    clean_axis(ax)
    save(fig, out_dir, "fig2b_ef_bland_altman")

    # ========== 修改2：容积散点图图例移至右上角 ==========
    if gt_edv is not None and pred_edv is not None and gt_esv is not None and pred_esv is not None:
        fig, ax = plt.subplots(figsize=(3.35, 2.55))
        ax.scatter(gt_edv, pred_edv, s=7, alpha=0.35, color=PALETTE["blue"], edgecolors="none", label="EDV", rasterized=True)
        ax.scatter(gt_esv, pred_esv, s=7, alpha=0.35, color=PALETTE["orange"], edgecolors="none", label="ESV", rasterized=True)
        vals = np.concatenate([gt_edv, pred_edv, gt_esv, pred_esv])
        lo, hi = np.nanpercentile(vals, [1, 99])
        ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["gray"], lw=1)
        ax.set_xlabel("Reference volume (mL)")
        ax.set_ylabel("Predicted volume (mL)")
        ax.legend(frameon=False, loc="upper right")
        clean_axis(ax)
        save(fig, out_dir, "fig2c_volume_scatter")

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    labels = ["EF < 40%", "EF 40–50%", "EF ≥ 50%"]
    masks = [gt_ef < 40, (gt_ef >= 40) & (gt_ef < 50), gt_ef >= 50]
    values = [np.nanmean(np.abs(pred_ef[m] - gt_ef[m])) for m in masks]
    ax.bar(labels, values, color=[PALETTE["red"], PALETTE["orange"], PALETTE["blue"]], alpha=0.85)
    ax.set_ylabel("EF-MAE (%)")
    ax.set_xticklabels(labels, rotation=0)
    clean_axis(ax)
    save(fig, out_dir, "fig2d_ef_range_mae")


def make_interval_figures(uq_df, table2, table3, out_dir):
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    plot_df = table2[table2["Method"].str.contains("0.05")].copy()
    labels = ["U0", "U1", "U2"]
    ax.scatter(plot_df["Width"], plot_df["Cov."], s=70, color=[PALETTE["gray"], PALETTE["orange"], PALETTE["blue"]])
    for x, y, lab in zip(plot_df["Width"], plot_df["Cov."], labels):
        ax.text(x, y + 0.25, lab, ha="center", va="bottom", fontsize=7)
    ax.axhline(95, color=PALETTE["red"], ls="--", lw=1)
    ax.set_xlabel("Mean interval width")
    ax.set_ylabel("Coverage (%)")
    clean_axis(ax)
    save(fig, out_dir, "fig3a_coverage_width")

    if uq_df is not None:
        l, u = detect_interval(uq_df, "u2")
        if l and u:
            lower = pd.to_numeric(uq_df[l], errors="coerce")
            upper = pd.to_numeric(uq_df[u], errors="coerce")
            width = (upper - lower).dropna()

            fig, ax = plt.subplots(figsize=(3.35, 2.55))
            ax.hist(width, bins=30, color=PALETTE["blue"], alpha=0.85)
            ax.set_xlabel("U2 interval width")
            ax.set_ylabel("Number of cases")
            clean_axis(ax)
            save(fig, out_dir, "fig3b_u2_width_distribution")
        else:
            print("[SKIP] U2 width distribution: interval columns not found")
    else:
        print("[SKIP] U2 width distribution: UQ file missing")

    # ========== 修改3：堆叠柱状图图例移至右上角 ==========
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    thresholds = ["40%", "50%"]
    defer = table3["Def."].to_numpy(float)
    actionable = 100 - defer
    ax.bar(thresholds, actionable, color=PALETTE["green"], alpha=0.85, label="Actionable")
    ax.bar(thresholds, defer, bottom=actionable, color=PALETTE["light_gray"], label="Deferred")
    ax.set_ylabel("Fraction (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper right")
    clean_axis(ax)
    save(fig, out_dir, "fig3c_actionable_deferred")

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.plot(thresholds, table3["Act. Acc."], marker="o", lw=1.8, color=PALETTE["purple"])
    ax.set_ylabel("Actionable accuracy (%)")
    ax.set_ylim(95, 100.2)
    clean_axis(ax)
    save(fig, out_dir, "fig3d_actionable_accuracy")


def make_uncertainty_figures(table5, table6, out_dir):
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.plot(table5["Reject"], table5["EF-MAE"], marker="o", lw=1.8, color=PALETTE["blue"])
    ax.set_xlabel("Rejected cases (%)")
    ax.set_ylabel("Retained EF-MAE (%)")
    clean_axis(ax)
    save(fig, out_dir, "fig4a_rejection_curve")

    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    src = table6["Source"].iloc[::-1]
    val = table6["n"].iloc[::-1]
    ax.barh(src, val, color=PALETTE["green"], alpha=0.85)
    ax.set_xlabel("Number of cases")
    clean_axis(ax)
    save(fig, out_dir, "fig4b_source_distribution")

    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    ax.barh(table6["Source"].iloc[::-1], table6["EF-MAE"].iloc[::-1], color=PALETTE["orange"], alpha=0.85)
    ax.set_xlabel("EF-MAE (%)")
    clean_axis(ax)
    save(fig, out_dir, "fig4c_source_ef_mae")

    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    ax.barh(table6["Source"].iloc[::-1], table6["Width"].iloc[::-1], color=PALETTE["purple"], alpha=0.82)
    ax.set_xlabel("Mean interval width")
    clean_axis(ax)
    save(fig, out_dir, "fig4d_source_interval_width")

    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    ax.barh(table6["Source"].iloc[::-1], table6["Cov."].iloc[::-1], color=PALETTE["blue"], alpha=0.82)
    ax.axvline(95, color=PALETTE["red"], ls="--", lw=1)
    ax.set_xlabel("Coverage (%)")
    ax.set_xlim(85, 100)
    clean_axis(ax)
    save(fig, out_dir, "fig4e_source_coverage")


def make_temporal_figures(test_df, table7, out_dir):
    x = np.linspace(0, 1, 64)
    volume = mean_vector(test_df, "volume_curve_json", 64) if test_df is not None else None
    ed_w = mean_vector(test_df, "ed_weights_json", 64) if test_df is not None else None
    es_w = mean_vector(test_df, "es_weights_json", 64) if test_df is not None else None

    if volume is not None:
        volume = normalize01(volume)
        ed_prob = softmax_curve(volume, temperature=0.5)
        es_prob = softmax_curve(-volume, temperature=0.5)

        fig, ax = plt.subplots(figsize=(3.35, 2.25))
        ax.plot(x, volume, color=PALETTE["black"], lw=1.8)
        ax.set_xlabel("Normalized time")
        ax.set_ylabel("Normalized evidence")
        clean_axis(ax)
        save(fig, out_dir, "fig5a_volume_curve")

        # ========== 修改4：概率曲线图图例移至右上角 ==========
        fig, ax = plt.subplots(figsize=(3.35, 2.25))
        ax.plot(x, ed_prob, color=PALETTE["blue"], lw=1.7, label="ED probability")
        ax.plot(x, es_prob, color=PALETTE["red"], lw=1.7, label="ES probability")
        ax.set_xlabel("Normalized time")
        ax.set_ylabel("Probability")
        ax.legend(frameon=False, loc="upper right")
        clean_axis(ax)
        save(fig, out_dir, "fig5b_soft_extrema_probability")
    else:
        print("[SKIP] Temporal volume/probability figures: missing volume_curve_json")

    # ========== 修改5：端点权重图图例移至右上角 ==========
    if ed_w is not None and es_w is not None:
        fig, ax = plt.subplots(figsize=(3.35, 2.25))
        ax.plot(x, ed_w, color=PALETTE["blue"], lw=1.7, label="ED weights")
        ax.plot(x, es_w, color=PALETTE["red"], lw=1.7, label="ES weights")
        ax.set_xlabel("Normalized time")
        ax.set_ylabel("Weight")
        ax.legend(frameon=False, loc="upper right")
        clean_axis(ax)
        save(fig, out_dir, "fig5c_endpoint_weights")
    else:
        print("[SKIP] Endpoint weights figure: missing ed_weights_json/es_weights_json")

    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    rel = table7["Increase"].to_numpy(float)
    low = np.array([47.2, 32.1])
    high = np.array([80.7, 50.8])
    yerr = np.vstack([rel - low, high - rel])
    ax.bar(["ED", "ES"], rel, yerr=yerr, capsize=3, color=[PALETTE["blue"], PALETTE["red"]], alpha=0.85)
    ax.set_ylabel("Relative enrichment (%)")
    clean_axis(ax)
    save(fig, out_dir, "fig5d_endpoint_enrichment")


def make_mimic_figures(table8a, table8b, out_dir):
    labels = [f"{a}\n{b}" for a, b in zip(table8a["Label"], table8a["Setting"])]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.bar(x, table8a["EF-MAE"], color=PALETTE["orange"], alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("EF-MAE (%)")
    clean_axis(ax)
    save(fig, out_dir, "fig6a_mimic_ef_mae")

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.plot(x, table8a["Cov."], marker="o", lw=1.6, color=PALETTE["blue"])
    ax.axhline(95, color=PALETTE["red"], ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("U2 coverage (%)")
    ax.set_ylim(75, 100)
    clean_axis(ax)
    save(fig, out_dir, "fig6b_mimic_coverage")

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.bar(x, table8a["Width"], color=PALETTE["purple"], alpha=0.82)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("U2 interval width")
    clean_axis(ax)
    save(fig, out_dir, "fig6c_mimic_interval_width")

    # ========== 修改6：暂缓率折线图图例移至右上角 ==========
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.plot(x, table8b["T40 Def."], marker="o", lw=1.5, color=PALETTE["green"], label="40% threshold")
    ax.plot(x, table8b["T50 Def."], marker="s", lw=1.5, color=PALETTE["purple"], label="50% threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Defer rate (%)")
    ax.legend(frameon=False, loc="upper right")
    clean_axis(ax)
    save(fig, out_dir, "fig6d_mimic_defer_rate")

    cal_labels = ["A4C\nraw", "A4C\ncal.", "BP\nraw", "BP\ncal."]
    edv = [42.01, 30.00, 39.43, 28.09]
    esv = [19.77, 16.25, 19.16, 15.68]
    xx = np.arange(len(cal_labels))

    # ========== 修改7：容积柱状图图例移至右上角 ==========
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.bar(xx - 0.18, edv, width=0.36, color=PALETTE["blue"], alpha=0.85, label="EDV")
    ax.bar(xx + 0.18, esv, width=0.36, color=PALETTE["red"], alpha=0.85, label="ESV")
    ax.set_xticks(xx)
    ax.set_xticklabels(cal_labels)
    ax.set_ylabel("MAE (mL)")
    ax.legend(frameon=False, loc="upper right")
    clean_axis(ax)
    save(fig, out_dir, "fig6e_mimic_volume_calibration")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/mnt/tim")
    parser.add_argument("--run", default="stage2_tim_v2_one_shot_tracing_fixed")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    set_ieee_style()

    root = Path(args.root)
    base = root / "outputs" / args.run
    out_dir = Path(args.out_dir) if args.out_dir else base / "paper_figs_tim_final_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_path = base / "checkpoints/eval_test_10clips_best_mae/predictions.csv"
    uq_path = base / "uq/gp_multisource_conformal_test_noleak_alpha005.csv"

    test_df = read_csv(test_path)
    uq_df = read_csv(uq_path)

    table1, table2, table3, table4, table5, table6, table7, table8a, table8b = build_tables(out_dir)

    make_point_figures(test_df, out_dir)
    make_interval_figures(uq_df, table2, table3, out_dir)
    make_uncertainty_figures(table5, table6, out_dir)
    make_temporal_figures(test_df, table7, out_dir)
    make_mimic_figures(table8a, table8b, out_dir)

    readme = f"""# TIM final figures v2

This directory contains separate IEEE-style figures.

Main changes from the previous version:
1. All combined multi-panel figures are split into individual figures.
2. Long source names are shown with horizontal bar plots.
3. MIMIC labels use compact two-line tick labels.
4. Internal long subplot titles are removed.
5. Tables are shortened and the MIMIC table is split into interval and triage tables.
6. All legends and annotation texts are aligned to the upper right of axes.

Output directory:
{out_dir}

Recommended main-text figures:
- fig2a_ef_scatter
- fig2b_ef_bland_altman
- fig2c_volume_scatter
- fig2d_ef_range_mae
- fig3a_coverage_width
- fig3b_u2_width_distribution
- fig3c_actionable_deferred
- fig3d_actionable_accuracy
- fig4a_rejection_curve
- fig4b_source_distribution
- fig4c_source_ef_mae
- fig4d_source_interval_width
- fig5a_volume_curve
- fig5b_soft_extrema_probability
- fig5c_endpoint_weights
- fig5d_endpoint_enrichment

Recommended supplementary / discussion figures:
- fig6a_mimic_ef_mae
- fig6b_mimic_coverage
- fig6c_mimic_interval_width
- fig6d_mimic_defer_rate
- fig6e_mimic_volume_calibration
"""
    (out_dir / "README_v2_figures.md").write_text(readme, encoding="utf-8")

    print("Done.")
    print("Saved separate figures and cleaned tables to:")
    print(out_dir)


if __name__ == "__main__":
    main()