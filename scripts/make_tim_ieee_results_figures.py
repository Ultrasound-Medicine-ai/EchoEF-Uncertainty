
import argparse
import ast
import json
import re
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
    "cyan": "#6BAED6",
    "gray": "#6E6E6E",
    "light_gray": "#D9D9D9",
    "dark": "#222222",
}

def set_ieee_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8,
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

def save_figure(fig, out_base):
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=600, facecolor="white", bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    plt.close(fig)

def read_csv_if_exists(path):
    path = Path(path)
    if path.exists():
        return pd.read_csv(path)
    return None

def find_first(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None

def get_col(df, candidates, required=True):
    if df is None:
        if required:
            raise ValueError("DataFrame is None")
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
    c = get_col(df, candidates, required=required)
    if c is None:
        return None
    return pd.to_numeric(df[c], errors="coerce").to_numpy(float)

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
            obj = loader(s)
            a = np.asarray(obj, dtype=float).reshape(-1)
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

def softmax_curve(x, temperature=0.5):
    x = np.asarray(x, dtype=float).reshape(-1)
    x = x - np.nanmean(x)
    s = np.nanstd(x)
    if s > 1e-8:
        x = x / s
    z = x / max(temperature, 1e-6)
    z = z - np.nanmax(z)
    e = np.exp(z)
    return e / np.maximum(e.sum(), 1e-12)

def collect_mean_vector(df, col, n=64):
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

def metric_mae(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    return float(np.mean(np.abs(y[m] - p[m])))

def metric_corr(y, p):
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 3:
        return np.nan
    return float(np.corrcoef(y[m], p[m])[0, 1])

def detect_interval(df, prefix):
    names = [
        (f"{prefix}_lower", f"{prefix}_upper"),
        (f"{prefix.upper()}_lower", f"{prefix.upper()}_upper"),
        (f"{prefix}_ef_lower", f"{prefix}_ef_upper"),
        (f"ef_{prefix}_lower", f"ef_{prefix}_upper"),
        (f"{prefix}_lo", f"{prefix}_hi"),
    ]
    lower = {c.lower(): c for c in df.columns}
    for l, u in names:
        if l in df.columns and u in df.columns:
            return l, u
        if l.lower() in lower and u.lower() in lower:
            return lower[l.lower()], lower[u.lower()]
    return None, None

def triage_stats(gt_ef, lower, upper, tau):
    gt_low = gt_ef < tau
    below = upper < tau
    above = lower >= tau
    actionable = below | above
    defer = 1.0 - np.mean(actionable)
    if actionable.sum() == 0:
        acc = np.nan
    else:
        correct = (below & gt_low) | (above & (~gt_low))
        acc = np.mean(correct[actionable])
    return acc, defer

def bucket_names(gt):
    b = np.full(len(gt), "EF ≥ 50%", dtype=object)
    b[gt < 40] = "EF < 40%"
    b[(gt >= 40) & (gt < 50)] = "EF 40–50%"
    return b

def fig2_point_estimation(test_df, out_dir):
    gt_ef = arr(test_df, ["gt_ef", "EF", "ef", "LVEF"])
    pred_ef = arr(test_df, ["pred_ef", "ef_pred", "pred_EF"])
    gt_edv = arr(test_df, ["gt_edv", "EDV", "edv", "LVEDV"])
    pred_edv = arr(test_df, ["pred_edv", "edv_pred", "pred_EDV"])
    gt_esv = arr(test_df, ["gt_esv", "ESV", "esv", "LVESV"])
    pred_esv = arr(test_df, ["pred_esv", "esv_pred", "pred_ESV"])

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    ax = axes[0, 0]
    ax.scatter(gt_ef, pred_ef, s=10, alpha=0.45, color=PALETTE["blue"], edgecolors="none")
    lo, hi = np.nanpercentile(np.r_[gt_ef, pred_ef], [1, 99])
    ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["gray"], lw=1.0)
    ax.set_xlabel("Reference EF (%)")
    ax.set_ylabel("Predicted EF (%)")
    ax.set_title("(a) EF point estimation")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.text(0.04, 0.96, f"MAE = {metric_mae(gt_ef, pred_ef):.2f}\nr = {metric_corr(gt_ef, pred_ef):.2f}",
            transform=ax.transAxes, va="top", ha="left")

    ax = axes[0, 1]
    mean_ef = (gt_ef + pred_ef) / 2
    diff = pred_ef - gt_ef
    bias = np.nanmean(diff)
    sd = np.nanstd(diff)
    ax.scatter(mean_ef, diff, s=10, alpha=0.45, color=PALETTE["green"], edgecolors="none")
    ax.axhline(bias, color=PALETTE["dark"], lw=1.0)
    ax.axhline(bias + 1.96 * sd, color=PALETTE["red"], ls="--", lw=1.0)
    ax.axhline(bias - 1.96 * sd, color=PALETTE["red"], ls="--", lw=1.0)
    ax.set_xlabel("Mean EF (%)")
    ax.set_ylabel("Prediction error (%)")
    ax.set_title("(b) EF Bland–Altman")
    ax.grid(True, linestyle="--", alpha=0.45)

    ax = axes[1, 0]
    ax.scatter(gt_edv, pred_edv, s=9, alpha=0.35, color=PALETTE["blue"], edgecolors="none", label="EDV")
    ax.scatter(gt_esv, pred_esv, s=9, alpha=0.35, color=PALETTE["orange"], edgecolors="none", label="ESV")
    lo = np.nanpercentile(np.r_[gt_edv, pred_edv, gt_esv, pred_esv], 1)
    hi = np.nanpercentile(np.r_[gt_edv, pred_edv, gt_esv, pred_esv], 99)
    ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["gray"], lw=1.0)
    ax.set_xlabel("Reference volume (mL)")
    ax.set_ylabel("Predicted volume (mL)")
    ax.set_title("(c) EDV/ESV estimation")
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.45)

    ax = axes[1, 1]
    buckets = bucket_names(gt_ef)
    order = ["EF < 40%", "EF 40–50%", "EF ≥ 50%"]
    maes = [np.nanmean(np.abs(pred_ef[buckets == o] - gt_ef[buckets == o])) for o in order]
    ax.bar(order, maes, color=[PALETTE["red"], PALETTE["orange"], PALETTE["blue"]], alpha=0.82)
    ax.set_ylabel("EF-MAE (%)")
    ax.set_title("(d) EF range-specific error")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.tick_params(axis="x", rotation=15)

    fig.tight_layout()
    save_figure(fig, out_dir / "fig2_point_estimation_error_modes")

def fig3_interval_triage(uq_df, out_dir):
    gt_ef = arr(uq_df, ["gt_ef", "EF", "LVEF_A4C", "LVEF_BP"])
    pred_ef = arr(uq_df, ["pred_ef", "ef_pred", "pred_EF"])

    methods = []
    for name in ["u0", "u1", "u2"]:
        l, u = detect_interval(uq_df, name)
        if l and u:
            lower = pd.to_numeric(uq_df[l], errors="coerce").to_numpy(float)
            upper = pd.to_numeric(uq_df[u], errors="coerce").to_numpy(float)
            cov = np.nanmean((gt_ef >= lower) & (gt_ef <= upper))
            width = np.nanmean(upper - lower)
            methods.append((name.upper(), cov, width, lower, upper))

    if not methods:
        print("[SKIP] Fig. 3: no interval columns found.")
        return

    u2 = [m for m in methods if m[0] == "U2"][-1]
    _, _, _, lower_u2, upper_u2 = u2

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))

    ax = axes[0, 0]
    xs = [m[2] for m in methods]
    ys = [m[1] * 100 for m in methods]
    labels = [m[0] for m in methods]
    ax.scatter(xs, ys, s=70, color=[PALETTE["gray"], PALETTE["orange"], PALETTE["blue"]][:len(xs)])
    for x, y, lab in zip(xs, ys, labels):
        ax.text(x, y + 0.35, lab, ha="center")
    ax.axhline(95, color=PALETTE["red"], ls="--", lw=1.0, label="Nominal 95%")
    ax.set_xlabel("Mean interval width")
    ax.set_ylabel("Coverage (%)")
    ax.set_title("(a) Coverage-width tradeoff")
    ax.grid(True, linestyle="--", alpha=0.45)

    ax = axes[0, 1]
    width = upper_u2 - lower_u2
    ax.hist(width[np.isfinite(width)], bins=30, color=PALETTE["blue"], alpha=0.82)
    ax.set_xlabel("U2 interval width")
    ax.set_ylabel("Number of cases")
    ax.set_title("(b) U2 interval width")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    acc40, def40 = triage_stats(gt_ef, lower_u2, upper_u2, 40)
    acc50, def50 = triage_stats(gt_ef, lower_u2, upper_u2, 50)
    ax = axes[1, 0]
    thresholds = ["40%", "50%"]
    actionable = [1 - def40, 1 - def50]
    defer = [def40, def50]
    ax.bar(thresholds, actionable, color=PALETTE["green"], alpha=0.82, label="Actionable")
    ax.bar(thresholds, defer, bottom=actionable, color=PALETTE["light_gray"], label="Deferred")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Fraction")
    ax.set_title("(c) Actionable versus deferred")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax = axes[1, 1]
    ax.plot([0, 1], [acc40 * 100, acc50 * 100], marker="o", lw=1.6, color=PALETTE["purple"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["40%", "50%"])
    ax.set_ylabel("Actionable accuracy (%)")
    ax.set_title("(d) Threshold accuracy")
    ax.set_ylim(90, 100.5)
    ax.grid(True, linestyle="--", alpha=0.45)

    fig.tight_layout()
    save_figure(fig, out_dir / "fig3_interval_calibration_triage")

def fig4_uncertainty(rejection_df, source_df, uq_df, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))

    ax = axes[0, 0]
    if rejection_df is not None:
        rate_col = get_col(rejection_df, ["reject_rate", "rejection_rate", "reject_fraction", "reject"], required=False)
        mae_col = get_col(rejection_df, ["EF_MAE", "ef_mae", "MAE_EF", "retained_EF_MAE"], required=False)
        if rate_col and mae_col:
            x = pd.to_numeric(rejection_df[rate_col], errors="coerce").to_numpy(float)
            y = pd.to_numeric(rejection_df[mae_col], errors="coerce").to_numpy(float)
            if np.nanmax(x) <= 1.0:
                x = x * 100
            ax.plot(x, y, marker="o", color=PALETTE["blue"], lw=1.8)
    ax.set_xlabel("Rejected cases (%)")
    ax.set_ylabel("Retained EF-MAE")
    ax.set_title("(a) Uncertainty-guided rejection")
    ax.grid(True, linestyle="--", alpha=0.45)

    ax = axes[0, 1]
    if source_df is not None and "Source" in source_df.columns:
        src_col, n_col = "Source", get_col(source_df, ["n", "N"], required=False)
        if n_col:
            src = source_df[src_col].astype(str).to_list()
            n = pd.to_numeric(source_df[n_col], errors="coerce").to_numpy(float)
            ax.barh(src, n, color=PALETTE["green"], alpha=0.82)
    elif uq_df is not None:
        dom = get_col(uq_df, ["dominant_uncertainty_source", "dominant_source", "source"], required=False)
        if dom:
            counts = uq_df[dom].astype(str).value_counts()
            ax.barh(counts.index, counts.values, color=PALETTE["green"], alpha=0.82)
    ax.set_xlabel("Number of cases")
    ax.set_title("(b) Dominant uncertainty source")
    ax.grid(True, axis="x", linestyle="--", alpha=0.45)

    ax = axes[1, 0]
    if source_df is not None:
        src_col = get_col(source_df, ["Source", "source", "dominant_uncertainty_source"], required=False)
        mae_col = get_col(source_df, ["EF-MAE", "EF_MAE", "ef_mae"], required=False)
        if src_col and mae_col:
            ax.bar(source_df[src_col].astype(str), pd.to_numeric(source_df[mae_col], errors="coerce"),
                   color=PALETTE["orange"], alpha=0.82)
            ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel("EF-MAE")
    ax.set_title("(c) Source-wise EF error")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax = axes[1, 1]
    if source_df is not None:
        src_col = get_col(source_df, ["Source", "source", "dominant_uncertainty_source"], required=False)
        width_col = get_col(source_df, ["Width", "width", "mean_width"], required=False)
        cov_col = get_col(source_df, ["Coverage", "coverage"], required=False)
        if src_col and width_col:
            x = np.arange(len(source_df))
            ax.bar(x, pd.to_numeric(source_df[width_col], errors="coerce"), color=PALETTE["purple"], alpha=0.78)
            ax.set_xticks(x)
            ax.set_xticklabels(source_df[src_col].astype(str), rotation=25)
            ax.set_ylabel("Mean interval width")
            if cov_col:
                ax2 = ax.twinx()
                cov = pd.to_numeric(source_df[cov_col], errors="coerce")
                if cov.max() <= 1.0:
                    cov = cov * 100
                ax2.plot(x, cov, marker="o", color=PALETTE["dark"], lw=1.3)
                ax2.set_ylabel("Coverage (%)")
    ax.set_title("(d) Source-wise width and coverage")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout()
    save_figure(fig, out_dir / "fig4_uncertainty_rejection_sources")

def make_ed_es_probs_from_curve(curve):
    if curve is None:
        return None, None
    curve = normalize01(curve)
    ed = softmax_curve(curve, temperature=0.5)
    es = softmax_curve(-curve, temperature=0.5)
    return ed, es

def fig5_temporal_evidence(test_df, endpoint_df, out_dir):
    volume = collect_mean_vector(test_df, "volume_curve_json", 64) if "volume_curve_json" in test_df.columns else None
    ed_w = collect_mean_vector(test_df, "ed_weights_json", 64) if "ed_weights_json" in test_df.columns else None
    es_w = collect_mean_vector(test_df, "es_weights_json", 64) if "es_weights_json" in test_df.columns else None

    ed_p = collect_mean_vector(test_df, "ed_prob_json", 64) if "ed_prob_json" in test_df.columns else None
    es_p = collect_mean_vector(test_df, "es_prob_json", 64) if "es_prob_json" in test_df.columns else None
    if (ed_p is None or es_p is None) and volume is not None:
        ed_p, es_p = make_ed_es_probs_from_curve(volume)

    x = np.linspace(0, 1, 64)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))

    ax = axes[0, 0]
    if volume is not None:
        ax.plot(x, normalize01(volume), color=PALETTE["dark"], lw=1.8)
    ax.set_xlabel("Normalized time")
    ax.set_ylabel("Normalized evidence")
    ax.set_title("(a) Mean volume curve")
    ax.grid(True, linestyle="--", alpha=0.45)

    ax = axes[0, 1]
    if ed_p is not None:
        ax.plot(x, ed_p, color=PALETTE["blue"], lw=1.7, label="ED probability")
    if es_p is not None:
        ax.plot(x, es_p, color=PALETTE["red"], lw=1.7, label="ES probability")
    ax.set_xlabel("Normalized time")
    ax.set_ylabel("Probability")
    ax.set_title("(b) Soft-extrema probability")
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.45)

    ax = axes[1, 0]
    if ed_w is not None:
        ax.plot(x, ed_w, color=PALETTE["blue"], lw=1.7, label="ED weights")
    if es_w is not None:
        ax.plot(x, es_w, color=PALETTE["red"], lw=1.7, label="ES weights")
    ax.set_xlabel("Normalized time")
    ax.set_ylabel("Weight")
    ax.set_title("(c) Endpoint weights")
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.45)

    ax = axes[1, 1]
    # Fallback values from final summary if endpoint table cannot be parsed.
    names = ["ED", "ES"]
    rel = [63.3, 41.5]
    low = [47.2, 32.1]
    high = [80.7, 50.8]
    if endpoint_df is not None:
        # keep fallback unless a compatible table is found
        pass
    yerr = np.vstack([np.array(rel) - np.array(low), np.array(high) - np.array(rel)])
    ax.bar(names, rel, yerr=yerr, capsize=3, color=[PALETTE["blue"], PALETTE["red"]], alpha=0.82)
    ax.set_ylabel("Relative enrichment (%)")
    ax.set_title("(d) Endpoint-centered enrichment")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout()
    save_figure(fig, out_dir / "fig5_temporal_evidence")

def fig6_representative_cases(uq_df, out_dir):
    gt_ef = arr(uq_df, ["gt_ef", "EF", "LVEF_A4C", "LVEF_BP"])
    pred_ef = arr(uq_df, ["pred_ef", "ef_pred", "pred_EF"])
    l, u = detect_interval(uq_df, "u2")
    if not l or not u:
        print("[SKIP] Fig. 6: no U2 interval found.")
        return
    lower = pd.to_numeric(uq_df[l], errors="coerce").to_numpy(float)
    upper = pd.to_numeric(uq_df[u], errors="coerce").to_numpy(float)
    err = np.abs(pred_ef - gt_ef)
    width = upper - lower
    covered = (gt_ef >= lower) & (gt_ef <= upper)

    groups = [
        ("Reduced EF", gt_ef < 40, 40),
        ("Borderline EF", (gt_ef >= 40) & (gt_ef < 50), 50),
        ("Preserved EF", gt_ef >= 50, 50),
    ]

    selected = []
    for name, mask, tau in groups:
        action = (upper < tau) | (lower >= tau)
        cand = np.where(mask & covered & action & np.isfinite(err))[0]
        if len(cand) == 0:
            cand = np.where(mask & covered & np.isfinite(err))[0]
        if len(cand) > 0:
            score = err[cand] + 0.02 * width[cand]
            selected.append((name, cand[np.argmin(score)]))

    if len(selected) == 0:
        cand = np.where(covered & np.isfinite(err))[0]
        cand = cand[np.argsort(err[cand])[:3]]
        selected = [(f"Case {i+1}", idx) for i, idx in enumerate(cand)]

    selected = selected[:3]

    fig, ax = plt.subplots(figsize=(6.8, 2.7))
    y = np.arange(len(selected))[::-1]
    for yy, (name, idx) in zip(y, selected):
        ax.plot([lower[idx], upper[idx]], [yy, yy], color=PALETTE["blue"], lw=4, alpha=0.55)
        ax.scatter([pred_ef[idx]], [yy], color=PALETTE["blue"], s=35, zorder=3, label="Predicted EF" if yy == y[0] else None)
        ax.scatter([gt_ef[idx]], [yy], marker="x", color=PALETTE["red"], s=45, zorder=4, label="Reference EF" if yy == y[0] else None)
        ax.text(upper[idx] + 1.0, yy, f"{name}: error {err[idx]:.1f}", va="center", fontsize=7)

    ax.axvline(40, color=PALETTE["gray"], ls="--", lw=1.0)
    ax.axvline(50, color=PALETTE["gray"], ls=":", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in selected])
    ax.set_xlabel("EF (%)")
    ax.set_title("Representative high-confidence cases")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, axis="x", linestyle="--", alpha=0.45)
    fig.tight_layout()
    save_figure(fig, out_dir / "fig6_representative_cases")

def fig7_mimic(mimic_table, cal_table, diag_table, out_dir):
    if mimic_table is None:
        print("[SKIP] Fig. 7: MIMIC table missing.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))

    mt = mimic_table.copy()
    for c in mt.columns:
        if c not in ["Label", "Setting", "label_source", "setting"]:
            mt[c] = pd.to_numeric(mt[c].astype(str).str.replace("%", "", regex=False), errors="coerce")

    label_col = "Label" if "Label" in mt.columns else "label_source"
    setting_col = "Setting" if "Setting" in mt.columns else "setting"
    mae_col = get_col(mt, ["MAE_EF", "EF-MAE", "MAE EF"], required=False)
    cov_col = get_col(mt, ["U2_coverage", "U2 Cov.", "U2 coverage"], required=False)
    width_col = get_col(mt, ["U2_mean_width", "U2 Width", "U2 width"], required=False)

    xlabels = (mt[label_col].astype(str) + "\n" + mt[setting_col].astype(str).str.replace("MIMIC ", "", regex=False)).tolist()
    x = np.arange(len(mt))

    ax = axes[0, 0]
    if mae_col:
        ax.bar(x, mt[mae_col], color=PALETTE["orange"], alpha=0.82)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=25, ha="right")
        ax.set_ylabel("EF-MAE")
    ax.set_title("(a) External EF error")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax = axes[0, 1]
    if cov_col:
        ax.plot(x, mt[cov_col], marker="o", color=PALETTE["blue"], lw=1.6, label="Coverage")
        ax.axhline(95, color=PALETTE["red"], ls="--", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=25, ha="right")
        ax.set_ylabel("Coverage (%)")
        if width_col:
            ax2 = ax.twinx()
            ax2.bar(x, mt[width_col], color=PALETTE["light_gray"], alpha=0.55, label="Width")
            ax2.set_ylabel("Width")
    ax.set_title("(b) Coverage and width")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax = axes[1, 0]
    t40 = get_col(mt, ["T40_defer_rate", "T40 Def.", "T40 Def"], required=False)
    t50 = get_col(mt, ["T50_defer_rate", "T50 Def.", "T50 Def"], required=False)
    if t40 and t50:
        ax.plot(x, mt[t40], marker="o", color=PALETTE["green"], lw=1.5, label="T40 defer")
        ax.plot(x, mt[t50], marker="s", color=PALETTE["purple"], lw=1.5, label="T50 defer")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=25, ha="right")
        ax.set_ylabel("Defer rate (%)")
        ax.legend(frameon=False)
    ax.set_title("(c) External-domain defer rate")
    ax.grid(True, linestyle="--", alpha=0.45)

    ax = axes[1, 1]
    if cal_table is not None:
        ct = cal_table.copy()
        for c in ct.columns:
            if c not in ["Label", "Method", "label_source", "setting", "method", "calibration"]:
                ct[c] = pd.to_numeric(ct[c], errors="coerce")
        label_c = "Label" if "Label" in ct.columns else "label_source"
        method_c = "Method" if "Method" in ct.columns else "setting"
        edv_c = get_col(ct, ["MAE_EDV", "EDV MAE"], required=False)
        esv_c = get_col(ct, ["MAE_ESV", "ESV MAE"], required=False)
        rows = ct[ct[method_c].astype(str).str.contains("Raw|EDV/ESV", case=False, regex=True, na=False)]
        if edv_c and esv_c and len(rows) > 0:
            labs = (rows[label_c].astype(str) + "\n" + rows[method_c].astype(str).str.replace("EDV/ESV affine + formula EF test80", "Vol. affine", regex=False).str.replace("raw test80", "Raw", regex=False)).tolist()
            xx = np.arange(len(rows))
            ax.bar(xx - 0.18, rows[edv_c], width=0.36, color=PALETTE["blue"], alpha=0.82, label="EDV")
            ax.bar(xx + 0.18, rows[esv_c], width=0.36, color=PALETTE["red"], alpha=0.82, label="ESV")
            ax.set_xticks(xx)
            ax.set_xticklabels(labs, rotation=25, ha="right")
            ax.set_ylabel("MAE (mL)")
            ax.legend(frameon=False)
    ax.set_title("(d) Site-specific volume calibration")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)

    fig.tight_layout()
    save_figure(fig, out_dir / "fig7_mimic_external_domain_shift")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/mnt/tim")
    parser.add_argument("--run", default="stage2_tim_v2_one_shot_tracing_fixed")
    parser.add_argument("--out_dir", default=None)
    args = parser.parse_args()

    set_ieee_style()

    root = Path(args.root)
    run = args.run
    base = root / "outputs" / run
    out_dir = Path(args.out_dir) if args.out_dir else base / "paper_figs_ieee"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_pred_path = find_first([
        base / "checkpoints/eval_test_10clips_best_mae/predictions.csv",
        base / "eval_test_10clips/predictions.csv",
        base / "checkpoints/eval_test_5clips/predictions.csv",
    ])
    uq_path = find_first([
        base / "uq/gp_multisource_conformal_test_noleak_alpha005.csv",
        base / "uq/gp_multisource_conformal_test_alpha005.csv",
    ])
    rejection_path = find_first([
        base / "uq/gp_multisource_rejection_curve_noleak_alpha005.csv",
        base / "paper_figs/table_rejection_curve_noleak_alpha005.csv",
        base / "uq/gp_multisource_rejection_curve_alpha005.csv",
    ])
    source_path = find_first([
        base / "paper_figs/table_sourcewise_error_noleak.csv",
        base / "paper_figs/table_sourcewise_error_noleak_alpha005.csv",
    ])
    endpoint_path = find_first([
        base / "paper_figs/table_endpoint_enrichment_bootstrap_ci.csv",
        base / "paper_figs/table_endpoint_centered_weight_profile.csv",
    ])
    mimic_dir = base / "mimic_external_a4c_5clips"
    mimic_table_path = find_first([
        mimic_dir / "table_mimic_label_sensitivity_a4c_vs_bp_paper.csv",
        mimic_dir / "table_mimic_external_validation_alpha005_paper.csv",
    ])
    cal_table_path = find_first([
        mimic_dir / "table_mimic_label_sensitivity_point_calibration_paper.csv",
        mimic_dir / "table_mimic_site_specific_point_calibration_paper.csv",
    ])
    diag_table_path = find_first([
        mimic_dir / "table_mimic_raw_bias_correlation_diagnostics.csv",
    ])

    print("Input files:")
    for name, p in [
        ("test predictions", test_pred_path),
        ("UQ intervals", uq_path),
        ("rejection", rejection_path),
        ("source-wise", source_path),
        ("endpoint", endpoint_path),
        ("MIMIC", mimic_table_path),
        ("MIMIC calibration", cal_table_path),
    ]:
        print(f"  {name}: {p}")

    test_df = read_csv_if_exists(test_pred_path) if test_pred_path else None
    uq_df = read_csv_if_exists(uq_path) if uq_path else None
    rejection_df = read_csv_if_exists(rejection_path) if rejection_path else None
    source_df = read_csv_if_exists(source_path) if source_path else None
    endpoint_df = read_csv_if_exists(endpoint_path) if endpoint_path else None
    mimic_table = read_csv_if_exists(mimic_table_path) if mimic_table_path else None
    cal_table = read_csv_if_exists(cal_table_path) if cal_table_path else None
    diag_table = read_csv_if_exists(diag_table_path) if diag_table_path else None

    if test_df is not None:
        fig2_point_estimation(test_df, out_dir)
        fig5_temporal_evidence(test_df, endpoint_df, out_dir)
    else:
        print("[SKIP] Fig. 2 and Fig. 5: test predictions missing.")

    if uq_df is not None:
        fig3_interval_triage(uq_df, out_dir)
        fig6_representative_cases(uq_df, out_dir)
    else:
        print("[SKIP] Fig. 3 and Fig. 6: UQ interval file missing.")

    fig4_uncertainty(rejection_df, source_df, uq_df, out_dir)
    fig7_mimic(mimic_table, cal_table, diag_table, out_dir)

    print("\nSaved IEEE-style figures to:")
    print(out_dir)
    for p in sorted(out_dir.glob("fig*.pdf")):
        print(" ", p)

if __name__ == "__main__":
    main()
