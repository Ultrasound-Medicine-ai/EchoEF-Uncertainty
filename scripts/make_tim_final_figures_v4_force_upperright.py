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

# ==== FORCE_UPPER_RIGHT_DISPLAY_BEGIN ====
# Put all legends inside the upper-right corner.
# Also move axes-relative annotation texts from left side to the right side.
from matplotlib.axes import Axes as _MPL_Axes

_ORIG_AXES_LEGEND = _MPL_Axes.legend
_ORIG_AXES_TEXT = _MPL_Axes.text

def _force_legend_upper_right(self, *args, **kwargs):
    kwargs["loc"] = "upper right"
    kwargs.pop("bbox_to_anchor", None)
    kwargs.setdefault("frameon", True)
    kwargs.setdefault("fancybox", False)
    kwargs.setdefault("borderpad", 0.25)
    kwargs.setdefault("handlelength", 1.20)
    kwargs.setdefault("labelspacing", 0.20)
    kwargs.setdefault("handletextpad", 0.40)
    return _ORIG_AXES_LEGEND(self, *args, **kwargs)

def _force_axes_text_right(self, x, y, s, *args, **kwargs):
    trans = kwargs.get("transform", None)

    # Only move annotation text written in axes coordinates.
    # Data labels, bar labels, and normal axis tick labels are not affected.
    if trans is self.transAxes:
        try:
            xf = float(x)
            yf = float(y)
            ss = str(s)
            is_left = xf <= 0.20

            if is_left:
                # Top-left statistics such as MAE/r/Bias/LoA move to right side.
                if yf >= 0.80:
                    x = 0.98
                    y = min(yf, 0.96)
                    kwargs["ha"] = "right"
                    kwargs["va"] = kwargs.get("va", "top")
                    # Add a light white background so text remains readable.
                    if "bbox" not in kwargs and any(k in ss for k in ["MAE", "Bias", "LoA", "rho", "ρ", "n =", "Q1", "Q5"]):
                        kwargs["bbox"] = dict(
                            boxstyle="square,pad=0.18",
                            facecolor="white",
                            edgecolor="#D9D9D9",
                            linewidth=0.5,
                            alpha=0.88,
                        )

                # Bottom-left annotations move to bottom-right.
                elif yf <= 0.25:
                    x = 0.98
                    kwargs["ha"] = "right"
                    kwargs["va"] = kwargs.get("va", "bottom")
        except Exception:
            pass

    return _ORIG_AXES_TEXT(self, x, y, s, *args, **kwargs)

_MPL_Axes.legend = _force_legend_upper_right
_MPL_Axes.text = _force_axes_text_right
# ==== FORCE_UPPER_RIGHT_DISPLAY_END ====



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
        if not c:
            continue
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
    return float(np.mean(np.abs(y[m] - p[m]))) if m.sum() else np.nan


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
    if y.size == 0:
        return y
    if y.size == n:
        return y
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, y.size), y)


def normalize01(y):
    y = np.asarray(y, dtype=float)
    if y.size == 0 or np.all(~np.isfinite(y)):
        return y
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
        ("ef_lower", "ef_upper"),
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


def rankdata_np(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    vals = np.unique(x[np.isfinite(x)])
    for v in vals:
        idx = np.where(x == v)[0]
        if len(idx) > 1:
            ranks[idx] = np.mean(ranks[idx])
    return ranks + 1.0


def spearmanr_np(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    rx = rankdata_np(x[m])
    ry = rankdata_np(y[m])
    return float(np.corrcoef(rx, ry)[0, 1])


def roc_auc_np(y_true, score):
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    m = np.isfinite(score)
    y_true = y_true[m]
    score = score[m]

    pos = score[y_true == 1]
    neg = score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan

    all_scores = np.concatenate([pos, neg])
    ranks = rankdata_np(all_scores)
    r_pos = np.sum(ranks[:len(pos)])
    auc = (r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
    return float(auc)


def detect_endpoint_cols(df):
    if df is None:
        return None, None, None

    ed = find_col(df, [
        "gt_ed_frame", "ed_frame", "ED_frame",
        "ed_index", "gt_ed_index", "ed_idx", "ED_index"
    ], required=False)

    es = find_col(df, [
        "gt_es_frame", "es_frame", "ES_frame",
        "es_index", "gt_es_index", "es_idx", "ES_index"
    ], required=False)

    nframes = find_col(df, [
        "num_frames", "number_of_frames", "frames",
        "n_frames", "video_num_frames"
    ], required=False)

    return ed, es, nframes


def map_frame_to_token(frame_idx, n_tokens, nframes=None):
    if nframes is not None and np.isfinite(nframes) and nframes > 1:
        return int(np.clip(round(frame_idx / max(nframes - 1, 1) * (n_tokens - 1)), 0, n_tokens - 1))
    return int(np.clip(round(frame_idx), 0, n_tokens - 1))


def centered_profile(df, center_col, weight_col, curve_col="volume_curve_json",
                     n_points=64, radius=16, nframe_col=None):
    offsets = np.arange(-radius, radius + 1)
    weight_profiles = []
    curve_profiles = []

    if df is None or center_col is None or weight_col not in df.columns:
        return None, None, None, 0

    for _, row in df.iterrows():
        curve = parse_vector(row.get(curve_col, ""))
        weight = parse_vector(row.get(weight_col, ""))

        if curve is None or weight is None:
            continue

        curve = normalize01(resample(curve, n_points))
        weight = normalize01(resample(weight, n_points))

        cval = pd.to_numeric(row.get(center_col, np.nan), errors="coerce")
        nframes = pd.to_numeric(row.get(nframe_col, np.nan), errors="coerce") if nframe_col else np.nan

        if not np.isfinite(cval):
            continue

        center = map_frame_to_token(cval, n_points, nframes)

        cp = []
        wp = []
        for off in offsets:
            j = center + off
            if 0 <= j < n_points:
                cp.append(curve[j])
                wp.append(weight[j])
            else:
                cp.append(np.nan)
                wp.append(np.nan)

        curve_profiles.append(cp)
        weight_profiles.append(wp)

    if len(weight_profiles) == 0:
        return None, None, None, 0

    return offsets, np.nanmean(curve_profiles, axis=0), np.nanmean(weight_profiles, axis=0), len(weight_profiles)


def make_endpoint_distance_table(df, out_dir, n_points=64):
    ed_col, es_col, nframe_col = detect_endpoint_cols(df)

    if df is None or ed_col is None or es_col is None:
        print("[SKIP] Endpoint distance table: GT ED/ES columns not found.")
        return None

    if "ed_weights_json" not in df.columns or "es_weights_json" not in df.columns:
        print("[SKIP] Endpoint distance table: endpoint weight columns not found.")
        return None

    rows = []

    for _, row in df.iterrows():
        ed_w = parse_vector(row.get("ed_weights_json", ""))
        es_w = parse_vector(row.get("es_weights_json", ""))

        if ed_w is None or es_w is None:
            continue

        ed_w = resample(ed_w, n_points)
        es_w = resample(es_w, n_points)

        if ed_w.size == 0 or es_w.size == 0:
            continue

        ed_peak = int(np.nanargmax(ed_w))
        es_peak = int(np.nanargmax(es_w))

        nframes = pd.to_numeric(row.get(nframe_col, np.nan), errors="coerce") if nframe_col else np.nan
        gt_ed = pd.to_numeric(row.get(ed_col, np.nan), errors="coerce")
        gt_es = pd.to_numeric(row.get(es_col, np.nan), errors="coerce")

        if not np.isfinite(gt_ed) or not np.isfinite(gt_es):
            continue

        gt_ed_tok = map_frame_to_token(gt_ed, n_points, nframes)
        gt_es_tok = map_frame_to_token(gt_es, n_points, nframes)

        ed_dist = abs(ed_peak - gt_ed_tok)
        es_dist = abs(es_peak - gt_es_tok)

        rows.append({
            "ed_peak_token": ed_peak,
            "gt_ed_token": gt_ed_tok,
            "ed_abs_distance_tokens": ed_dist,
            "ed_within_3_tokens": ed_dist <= 3,
            "ed_within_5_tokens": ed_dist <= 5,
            "es_peak_token": es_peak,
            "gt_es_token": gt_es_tok,
            "es_abs_distance_tokens": es_dist,
            "es_within_3_tokens": es_dist <= 3,
            "es_within_5_tokens": es_dist <= 5,
        })

    if len(rows) == 0:
        print("[SKIP] Endpoint distance table: no valid rows.")
        return None

    tab = pd.DataFrame(rows)

    summary = pd.DataFrame([{
        "n": len(tab),
        "ED mean distance (tokens)": tab["ed_abs_distance_tokens"].mean(),
        "ED median distance (tokens)": tab["ed_abs_distance_tokens"].median(),
        "ED within ±3 tokens (%)": tab["ed_within_3_tokens"].mean() * 100.0,
        "ED within ±5 tokens (%)": tab["ed_within_5_tokens"].mean() * 100.0,
        "ES mean distance (tokens)": tab["es_abs_distance_tokens"].mean(),
        "ES median distance (tokens)": tab["es_abs_distance_tokens"].median(),
        "ES within ±3 tokens (%)": tab["es_within_3_tokens"].mean() * 100.0,
        "ES within ±5 tokens (%)": tab["es_within_5_tokens"].mean() * 100.0,
    }])

    out_dir = Path(out_dir)
    tab.to_csv(out_dir / "endpoint_peak_distance_all_cases.csv", index=False)
    summary.to_csv(out_dir / "table_endpoint_peak_distance_summary.csv", index=False)

    print("[Endpoint distance summary]")
    print(summary.to_string(index=False))

    return summary


def find_uncertainty_score(df):
    if df is None:
        return None, None

    candidates = [
        "u2_sigma", "sigma_u2", "sigma", "pred_sigma",
        "uncertainty_score", "uncertainty", "u2_uncertainty",
        "multi_source_uncertainty", "multi_clip_std_ef",
        "clip_std_ef", "branch_disagreement",
        "self_curve_disagreement", "phase_uncertainty",
    ]

    col = find_col(df, candidates, required=False)
    if col is not None:
        return col, pd.to_numeric(df[col], errors="coerce").to_numpy(float)

    l, u = detect_interval(df, "u2")
    if l is not None and u is not None:
        lower = pd.to_numeric(df[l], errors="coerce").to_numpy(float)
        upper = pd.to_numeric(df[u], errors="coerce").to_numpy(float)
        return "U2 interval width", upper - lower

    return None, None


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
        "Coverage (%)": [89.97, 87.85, 87.07, 94.36, 95.14, 93.18],
        "Mean width (EF points)": [18.05, 17.20, 16.68, 22.48, 22.25, 20.96],
        "Low EF coverage (%)": [71.25, 78.75, 79.38, 78.13, 89.38, 86.88],
        "Mid EF coverage (%)": [82.40, 84.80, 83.20, 91.20, 90.40, 88.00],
        "Preserved EF coverage (%)": [93.95, 89.71, 88.80, 97.38, 96.67, 94.85],
    })

    table3 = pd.DataFrame({
        "Threshold": ["40%", "50%"],
        "Def. (%)": [22.65, 45.61],
        "Act. Acc. (%)": [98.99, 98.99],
        "95% CI": ["[98.34, 99.59]", "[98.20, 99.71]"],
    })

    table4 = pd.DataFrame({
        "Method": ["U0", "U2", "Leave-one-out"],
        "Coverage (%)": ["94.28", "93.18", "93.89--94.44"],
        "Mean width": ["22.44", "20.96", "21.24--21.58"],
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
        "Coverage (%)": [93.33, 93.21, 93.18, 93.33, 89.29],
        "Mean width": [17.46, 24.31, 17.82, 22.98, 29.89],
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
        "Coverage (%)": [80.73, 93.18, 85.81, 94.87],
        "Mean width (EF points)": [32.75, 49.49, 32.64, 49.35],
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
        "table1_point_estimation_v3.csv": table1,
        "table2_interval_calibration_v3.csv": table2,
        "table3_threshold_reporting_v3.csv": table3,
        "table4_u2_comparison_v3.csv": table4,
        "table5_rejection_v3.csv": table5,
        "table6_sourcewise_v3.csv": table6,
        "table7_endpoint_enrichment_v3.csv": table7,
        "table8a_mimic_interval_v3.csv": table8a,
        "table8b_mimic_reporting_v3.csv": table8b,
    }

    for name, df in tables.items():
        df.to_csv(out_dir / name, index=False)

    tex = []
    tex.append(latex_table(table1, "Point-estimation performance on EchoNet-Dynamic.", "tab:point_estimation"))
    tex.append(latex_table(table2, "Empirical interval calibration on EchoNet-Dynamic TEST.", "tab:interval_calibration"))
    tex.append(latex_table(table3, "Auxiliary threshold-aware reporting using U2 at $\\alpha=0.05$.", "tab:threshold_reporting", columnwidth=False))
    tex.append(latex_table(table4, "Comparison between global conformal calibration and U2.", "tab:u2_comparison"))
    tex.append(latex_table(table5, "Uncertainty-guided rejection using U2.", "tab:rejection"))
    tex.append(latex_table(table6, "Source-wise error and interval reliability.", "tab:sourcewise"))
    tex.append(latex_table(table7, "Endpoint-centered temporal evidence enrichment.", "tab:endpoint_enrichment", columnwidth=False))
    tex.append(latex_table(table8a, "MIMIC external-domain interval calibration.", "tab:mimic_interval"))
    tex.append(latex_table(table8b, "MIMIC external-domain threshold-aware reporting.", "tab:mimic_reporting"))

    (out_dir / "tables_latex_v3_clean.tex").write_text("\n\n".join(tex), encoding="utf-8")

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

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.scatter(gt_ef, pred_ef, s=8, alpha=0.45, color=PALETTE["blue"], edgecolors="none", rasterized=True)
    lo, hi = np.nanpercentile(np.r_[gt_ef, pred_ef], [1, 99])
    ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["gray"], lw=1)
    ax.set_xlabel("Reference EF (%)")
    ax.set_ylabel("Predicted EF (%)")
    ax.text(0.04, 0.96, f"MAE = {mae(gt_ef, pred_ef):.2f}\nr = {corr(gt_ef, pred_ef):.2f}",
            transform=ax.transAxes, va="top", ha="left")
    clean_axis(ax)
    save(fig, out_dir, "fig2a_ef_scatter")

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    mean_ef = (gt_ef + pred_ef) / 2
    diff = pred_ef - gt_ef
    bias = np.nanmean(diff)
    sd = np.nanstd(diff)
    upper = bias + 1.96 * sd
    lower = bias - 1.96 * sd

    ax.scatter(mean_ef, diff, s=8, alpha=0.45, color=PALETTE["green"], edgecolors="none", rasterized=True)
    ax.axhline(bias, color=PALETTE["black"], lw=1)
    ax.axhline(upper, color=PALETTE["red"], ls="--", lw=1)
    ax.axhline(lower, color=PALETTE["red"], ls="--", lw=1)
    ax.text(0.04, 0.96, f"Bias = {bias:.2f}\nLoA = [{lower:.2f}, {upper:.2f}]",
            transform=ax.transAxes, va="top", ha="left")
    ax.set_xlabel("Mean EF (%)")
    ax.set_ylabel("Predicted - reference EF (%)")
    clean_axis(ax)
    save(fig, out_dir, "fig2b_ef_bland_altman")

    if gt_edv is not None and pred_edv is not None and gt_esv is not None and pred_esv is not None:
        fig, ax = plt.subplots(figsize=(3.35, 2.55))
        ax.scatter(gt_edv, pred_edv, s=7, alpha=0.35, color=PALETTE["blue"], edgecolors="none", label="EDV", rasterized=True)
        ax.scatter(gt_esv, pred_esv, s=7, alpha=0.35, color=PALETTE["orange"], edgecolors="none", label="ESV", rasterized=True)
        vals = np.concatenate([gt_edv, pred_edv, gt_esv, pred_esv])
        lo, hi = np.nanpercentile(vals, [1, 99])
        ax.plot([lo, hi], [lo, hi], "--", color=PALETTE["gray"], lw=1)
        ax.set_xlabel("Reference volume (mL)")
        ax.set_ylabel("Predicted volume (mL)")
        ax.text(0.04, 0.96, f"EDV MAE = {mae(gt_edv, pred_edv):.2f} mL\nESV MAE = {mae(gt_esv, pred_esv):.2f} mL",
                transform=ax.transAxes, va="top", ha="left")
        ax.legend(frameon=False, loc="lower right")
        clean_axis(ax)
        save(fig, out_dir, "fig2c_volume_scatter")

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    labels = ["EF < 40%", "40% ≤ EF < 50%", "EF ≥ 50%"]
    masks = [gt_ef < 40, (gt_ef >= 40) & (gt_ef < 50), gt_ef >= 50]
    values = [np.nanmean(np.abs(pred_ef[m] - gt_ef[m])) for m in masks]
    ns = [int(np.sum(m & np.isfinite(gt_ef) & np.isfinite(pred_ef))) for m in masks]

    bars = ax.bar(labels, values, color=[PALETTE["red"], PALETTE["orange"], PALETTE["blue"]], alpha=0.85)
    for b, v, n in zip(bars, values, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}\nn={n}",
                ha="center", va="bottom", fontsize=7)

    ax.set_ylabel("EF-MAE (%)")
    ax.set_ylim(0, max(values) * 1.28)
    ax.set_xticklabels(labels, rotation=0)
    clean_axis(ax)
    save(fig, out_dir, "fig2d_ef_range_mae")


def make_interval_figures(uq_df, table2, table3, out_dir):
    cov_col = "Coverage (%)"
    width_col = "Mean width (EF points)"

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    colors = {"U0": PALETTE["gray"], "U1": PALETTE["orange"], "U2": PALETTE["blue"]}

    for _, row in table2.iterrows():
        method = str(row["Method"])
        model = method.split()[-1]
        marker = "o" if "0.05" in method else "s"
        ax.scatter(row[width_col], row[cov_col], s=62, marker=marker,
                   color=colors.get(model, PALETTE["blue"]), alpha=0.90)
        ax.text(row[width_col], row[cov_col] + 0.25, method,
                ha="center", va="bottom", fontsize=6)

    ax.axhline(95, color=PALETTE["red"], ls="--", lw=1, label="95% nominal")
    ax.axhline(90, color=PALETTE["gray"], ls=":", lw=1, label="90% nominal")
    ax.set_xlabel("Mean interval width (EF points)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.legend(frameon=False, loc="lower right")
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
            ax.axvline(width.mean(), color=PALETTE["red"], ls="--", lw=1, label=f"Mean {width.mean():.2f}")
            ax.axvline(width.median(), color=PALETTE["black"], ls=":", lw=1, label=f"Median {width.median():.2f}")
            ax.set_xlabel("U2 interval width (EF points)")
            ax.set_ylabel("Number of cases")
            ax.legend(frameon=False)
            clean_axis(ax)
            save(fig, out_dir, "fig3b_u2_width_distribution")
        else:
            print("[SKIP] U2 width distribution: interval columns not found")
    else:
        print("[SKIP] U2 width distribution: UQ file missing")

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    thresholds = ["40%", "50%"]
    defer = table3["Def. (%)"].to_numpy(float)
    actionable = 100 - defer

    ax.bar(thresholds, actionable, color=PALETTE["green"], alpha=0.85, label="Actionable")
    ax.bar(thresholds, defer, bottom=actionable, color=PALETTE["light_gray"], label="Deferred")

    for i, (a, d) in enumerate(zip(actionable, defer)):
        ax.text(i, a / 2, f"{a:.1f}%", ha="center", va="center", fontsize=7)
        ax.text(i, a + d / 2, f"{d:.1f}%", ha="center", va="center", fontsize=7)

    ax.set_ylabel("Fraction (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="center right")
    clean_axis(ax)
    save(fig, out_dir, "fig3c_actionable_deferred")

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.plot(thresholds, table3["Act. Acc. (%)"], marker="o", lw=1.8, color=PALETTE["purple"])
    ax.set_ylabel("Actionable accuracy (%)")
    ax.set_ylim(95, 100.2)
    clean_axis(ax)
    save(fig, out_dir, "fig3d_actionable_accuracy")


def make_uncertainty_figures(table5, table6, test_df, uq_df, out_dir):
    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.plot(table5["Reject"], table5["EF-MAE"], marker="o", lw=1.8, color=PALETTE["blue"], label="Uncertainty-based")
    ax.set_xlabel("Rejected cases (%)")
    ax.set_ylabel("Retained EF-MAE (%)")
    ax.legend(frameon=False)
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
    ax.barh(table6["Source"].iloc[::-1], table6["Mean width"].iloc[::-1], color=PALETTE["purple"], alpha=0.82)
    ax.set_xlabel("Mean interval width (EF points)")
    clean_axis(ax)
    save(fig, out_dir, "fig4d_source_interval_width")

    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    ax.barh(table6["Source"].iloc[::-1], table6["Coverage (%)"].iloc[::-1], color=PALETTE["blue"], alpha=0.82)
    ax.axvline(95, color=PALETTE["red"], ls="--", lw=1)
    ax.set_xlabel("Coverage (%)")
    ax.set_xlim(85, 100)
    clean_axis(ax)
    save(fig, out_dir, "fig4e_source_coverage")

    diag_df = uq_df if uq_df is not None else test_df

    gt_ef = arr(diag_df, ["gt_ef", "EF", "ef", "LVEF"], required=False) if diag_df is not None else None
    pred_ef = arr(diag_df, ["pred_ef", "ef_pred", "pred_EF"], required=False) if diag_df is not None else None

    if gt_ef is None or pred_ef is None:
        diag_df = test_df
        gt_ef = arr(diag_df, ["gt_ef", "EF", "ef", "LVEF"], required=False) if diag_df is not None else None
        pred_ef = arr(diag_df, ["pred_ef", "ef_pred", "pred_EF"], required=False) if diag_df is not None else None

    score_name, score = find_uncertainty_score(uq_df)
    if score is None:
        score_name, score = find_uncertainty_score(test_df)

    if gt_ef is None or pred_ef is None or score is None:
        print("[SKIP] Uncertainty diagnostics: missing EF or uncertainty score columns.")
        return

    min_n = min(len(gt_ef), len(pred_ef), len(score))
    gt_ef = gt_ef[:min_n]
    pred_ef = pred_ef[:min_n]
    score = score[:min_n]

    abs_err = np.abs(gt_ef - pred_ef)
    m = np.isfinite(abs_err) & np.isfinite(score)
    abs_err = abs_err[m]
    score = score[m]

    if len(abs_err) < 10:
        print("[SKIP] Uncertainty diagnostics: too few valid cases.")
        return

    rho = spearmanr_np(score, abs_err)
    auc5 = roc_auc_np(abs_err > 5.0, score)
    auc10 = roc_auc_np(abs_err > 10.0, score)

    fig, ax = plt.subplots(figsize=(3.35, 2.55))
    ax.scatter(score, abs_err, s=8, alpha=0.35, color=PALETTE["blue"], edgecolors="none", rasterized=True)
    ax.set_xlabel(score_name)
    ax.set_ylabel("|EF error|")
    ax.text(0.04, 0.96, f"Spearman ρ = {rho:.3f}", transform=ax.transAxes, va="top", ha="left")
    clean_axis(ax)
    save(fig, out_dir, "fig4f_uncertainty_vs_abs_error")

    try:
        bins = pd.qcut(score, q=5, labels=False, duplicates="drop")
        bdf = pd.DataFrame({"bin": bins, "abs_err": abs_err, "score": score}).dropna()
        bsum = bdf.groupby("bin").agg(
            n=("abs_err", "size"),
            score_mean=("score", "mean"),
            ef_mae=("abs_err", "mean"),
        ).reset_index()

        fig, ax = plt.subplots(figsize=(3.35, 2.55))
        ax.plot(bsum["bin"] + 1, bsum["ef_mae"], marker="o", lw=1.8, color=PALETTE["orange"])
        ax.set_xlabel("Uncertainty bin, low to high")
        ax.set_ylabel("EF-MAE (%)")
        clean_axis(ax)
        save(fig, out_dir, "fig4g_uncertainty_bins")

        bsum.to_csv(Path(out_dir) / "table_uncertainty_bins.csv", index=False)
    except Exception as e:
        print("[WARN] Could not generate uncertainty bins:", e)

    summary = pd.DataFrame([{
        "score": score_name,
        "n": len(abs_err),
        "spearman_rho_abs_error": rho,
        "AUROC_error_gt_5": auc5,
        "AUROC_error_gt_10": auc10,
    }])
    summary.to_csv(Path(out_dir) / "table_uncertainty_reliability.csv", index=False)

    print("[Uncertainty reliability]")
    print(summary.to_string(index=False))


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

        fig, ax = plt.subplots(figsize=(3.35, 2.25))
        ax.plot(x, ed_prob, color=PALETTE["blue"], lw=1.7, label="ED probability")
        ax.plot(x, es_prob, color=PALETTE["red"], lw=1.7, label="ES probability")
        ax.set_xlabel("Normalized time")
        ax.set_ylabel("Probability")
        ax.legend(frameon=False)
        clean_axis(ax)
        save(fig, out_dir, "fig5b_soft_extrema_probability")
    else:
        print("[SKIP] Temporal volume/probability figures: missing volume_curve_json")

    if ed_w is not None and es_w is not None:
        fig, ax = plt.subplots(figsize=(3.35, 2.25))
        ax.plot(x, normalize01(ed_w), color=PALETTE["blue"], lw=1.7, label="ED weights")
        ax.plot(x, normalize01(es_w), color=PALETTE["red"], lw=1.7, label="ES weights")
        ax.set_xlabel("Normalized time")
        ax.set_ylabel("Normalized weight")
        ax.legend(frameon=False)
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

    ed_col, es_col, nframe_col = detect_endpoint_cols(test_df)
    if test_df is None or ed_col is None or es_col is None:
        print("[SKIP] Endpoint-centered profiles: annotated ED/ES columns not found.")
        return

    if "ed_weights_json" not in test_df.columns or "es_weights_json" not in test_df.columns:
        print("[SKIP] Endpoint-centered profiles: endpoint weight columns not found.")
        return

    ed = centered_profile(test_df, ed_col, "ed_weights_json", nframe_col=nframe_col)
    es = centered_profile(test_df, es_col, "es_weights_json", nframe_col=nframe_col)

    if ed[0] is None or es[0] is None:
        print("[SKIP] Endpoint-centered profiles: could not compute profiles.")
        return

    offsets_ed, curve_ed, weight_ed, n_ed = ed
    offsets_es, curve_es, weight_es, n_es = es

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75))

    ax = axes[0]
    ax.plot(offsets_ed, curve_ed, color=PALETTE["black"], lw=1.8, label="Volume-evidence")
    ax.plot(offsets_ed, weight_ed, color=PALETTE["blue"], lw=1.7, ls="--", label="ED weight")
    ax.axvline(0, color=PALETTE["gray"], lw=1.1, ls="-.", label="Annotated ED")
    ax.set_xlabel("Frame offset from annotated ED")
    ax.set_ylabel("Normalized value")
    ax.text(0.04, 0.94, f"n = {n_ed}", transform=ax.transAxes, ha="left", va="top")
    ax.legend(frameon=False, loc="upper right")
    clean_axis(ax)

    ax = axes[1]
    ax.plot(offsets_es, curve_es, color=PALETTE["black"], lw=1.8, label="Volume-evidence")
    ax.plot(offsets_es, weight_es, color=PALETTE["red"], lw=1.7, ls=":", label="ES weight")
    ax.axvline(0, color=PALETTE["gray"], lw=1.1, ls="-.", label="Annotated ES")
    ax.set_xlabel("Frame offset from annotated ES")
    ax.set_ylabel("Normalized value")
    ax.text(0.04, 0.94, f"n = {n_es}", transform=ax.transAxes, ha="left", va="top")
    ax.legend(frameon=False, loc="upper right")
    clean_axis(ax)

    fig.tight_layout()
    save(fig, out_dir, "fig5e_endpoint_profile_combined")

    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    ax.plot(offsets_ed, curve_ed, color=PALETTE["black"], lw=1.8, label="Volume-evidence")
    ax.plot(offsets_ed, weight_ed, color=PALETTE["blue"], lw=1.7, ls="--", label="ED weight")
    ax.axvline(0, color=PALETTE["gray"], lw=1.1, ls="-.", label="Annotated ED")
    ax.set_xlabel("Frame offset from annotated ED")
    ax.set_ylabel("Normalized value")
    ax.legend(frameon=False)
    clean_axis(ax)
    save(fig, out_dir, "fig5f_endpoint_profile_ed")

    fig, ax = plt.subplots(figsize=(3.35, 2.25))
    ax.plot(offsets_es, curve_es, color=PALETTE["black"], lw=1.8, label="Volume-evidence")
    ax.plot(offsets_es, weight_es, color=PALETTE["red"], lw=1.7, ls=":", label="ES weight")
    ax.axvline(0, color=PALETTE["gray"], lw=1.1, ls="-.", label="Annotated ES")
    ax.set_xlabel("Frame offset from annotated ES")
    ax.set_ylabel("Normalized value")
    ax.legend(frameon=False)
    clean_axis(ax)
    save(fig, out_dir, "fig5g_endpoint_profile_es")

    make_endpoint_distance_table(test_df, out_dir)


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
    ax.plot(x, table8a["Coverage (%)"], marker="o", lw=1.6, color=PALETTE["blue"])
    ax.axhline(95, color=PALETTE["red"], ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("U2 coverage (%)")
    ax.set_ylim(75, 100)
    clean_axis(ax)
    save(fig, out_dir, "fig6b_mimic_coverage")

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.bar(x, table8a["Mean width (EF points)"], color=PALETTE["purple"], alpha=0.82)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("U2 width (EF points)")
    clean_axis(ax)
    save(fig, out_dir, "fig6c_mimic_interval_width")

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.plot(x, table8b["T40 Def."], marker="o", lw=1.5, color=PALETTE["green"], label="40% threshold")
    ax.plot(x, table8b["T50 Def."], marker="s", lw=1.5, color=PALETTE["purple"], label="50% threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Defer rate (%)")
    ax.legend(frameon=False)
    clean_axis(ax)
    save(fig, out_dir, "fig6d_mimic_defer_rate")

    cal_labels = ["A4C\nraw", "A4C\ncal.", "BP\nraw", "BP\ncal."]
    edv = [42.01, 30.00, 39.43, 28.09]
    esv = [19.77, 16.25, 19.16, 15.68]
    xx = np.arange(len(cal_labels))

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.bar(xx - 0.18, edv, width=0.36, color=PALETTE["blue"], alpha=0.85, label="EDV")
    ax.bar(xx + 0.18, esv, width=0.36, color=PALETTE["red"], alpha=0.85, label="ESV")
    ax.set_xticks(xx)
    ax.set_xticklabels(cal_labels)
    ax.set_ylabel("MAE (mL)")
    ax.legend(frameon=False)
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
    out_dir = Path(args.out_dir) if args.out_dir else base / "paper_figs_tim_final_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_path = base / "checkpoints/eval_test_10clips_best_mae/predictions.csv"
    uq_path = base / "uq/gp_multisource_conformal_test_noleak_alpha005.csv"

    test_df = read_csv(test_path)
    uq_df = read_csv(uq_path)

    if test_df is None:
        print(f"[WARN] Missing test predictions: {test_path}")
    else:
        print(f"[OK] Loaded test predictions: {test_path}, n={len(test_df)}")

    if uq_df is None:
        print(f"[WARN] Missing UQ file: {uq_path}")
    else:
        print(f"[OK] Loaded UQ file: {uq_path}, n={len(uq_df)}")

    table1, table2, table3, table4, table5, table6, table7, table8a, table8b = build_tables(out_dir)

    make_point_figures(test_df, out_dir)
    make_interval_figures(uq_df, table2, table3, out_dir)
    make_uncertainty_figures(table5, table6, test_df, uq_df, out_dir)
    make_temporal_figures(test_df, table7, out_dir)
    make_mimic_figures(table8a, table8b, out_dir)

    readme = f"""# TIM final figures v3

This directory contains updated IEEE-style figures and tables.

Main updates:
1. Fig.2 Bland-Altman now reports bias and 95% limits of agreement.
2. Fig.2 range-specific EF-MAE now reports subgroup sample size.
3. Fig.3 coverage-width tradeoff uses explicit coverage and EF-point width units.
4. Fig.4 adds uncertainty-error association diagnostics:
   - fig4f_uncertainty_vs_abs_error
   - fig4g_uncertainty_bins
   - table_uncertainty_reliability.csv
5. Fig.5 adds endpoint-centered profiles and endpoint peak-distance summary:
   - fig5e_endpoint_profile_combined
   - fig5f_endpoint_profile_ed
   - fig5g_endpoint_profile_es
   - table_endpoint_peak_distance_summary.csv
6. Table captions and columns avoid clinical-triage wording and use threshold-aware reporting.

Output directory:
{out_dir}
"""
    (out_dir / "README_v3_figures.md").write_text(readme, encoding="utf-8")

    print("Done.")
    print("Saved figures and tables to:")
    print(out_dir)


if __name__ == "__main__":
    main()
