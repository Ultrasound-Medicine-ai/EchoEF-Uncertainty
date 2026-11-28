import json
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RUN = "stage2_tim_v2_one_shot_tracing_fixed"
UQ_DIR = Path(f"outputs/{RUN}/uq")
FIG_DIR = Path(f"outputs/{RUN}/paper_figs")
FIG_DIR.mkdir(parents=True, exist_ok=True)

p = UQ_DIR / "gp_multisource_conformal_test_noleak_alpha005.csv"
df = pd.read_csv(p)

def parse_arr(x):
    if pd.isna(x):
        return np.array([])
    if isinstance(x, (list, tuple, np.ndarray)):
        return np.array(x, dtype=float)
    s = str(x)
    try:
        return np.array(json.loads(s), dtype=float)
    except Exception:
        try:
            return np.array(ast.literal_eval(s), dtype=float)
        except Exception:
            return np.array([])

required = [
    "case_id", "gt_ef", "pred_ef", "u2_lower", "u2_upper",
    "volume_curve_json", "ed_weights_json", "es_weights_json",
    "dominant_uncertainty_source",
]
missing = [c for c in required if c not in df.columns]
if missing:
    raise SystemExit(f"missing columns: {missing}")

df["abs_err_ef_tmp"] = (df["pred_ef"] - df["gt_ef"]).abs()
df["u2_width_tmp"] = df["u2_upper"] - df["u2_lower"]
df["cross_40_tmp"] = (df["u2_lower"] < 40) & (df["u2_upper"] >= 40)
df["cross_50_tmp"] = (df["u2_lower"] < 50) & (df["u2_upper"] >= 50)

# A: correct + narrow interval
case_A = (
    df[(df["abs_err_ef_tmp"] < 2.0) &
       (df["u2_width_tmp"] < df["u2_width_tmp"].quantile(0.25))]
      .sort_values(["abs_err_ef_tmp", "u2_width_tmp"])
      .head(1)
)

# B: high error + deferred by threshold crossing
case_B = (
    df[(df["abs_err_ef_tmp"] > df["abs_err_ef_tmp"].quantile(0.90)) &
       (df["cross_40_tmp"] | df["cross_50_tmp"])]
      .sort_values(["u2_width_tmp", "abs_err_ef_tmp"], ascending=False)
      .head(1)
)

# C: reduced EF + wide interval
case_C = (
    df[df["gt_ef"] < 40]
      .sort_values("u2_width_tmp", ascending=False)
      .head(1)
)

# D: borderline + threshold crossing
case_D = (
    df[(df["gt_ef"].between(40, 55)) & (df["cross_50_tmp"])]
      .sort_values("u2_width_tmp", ascending=False)
      .head(1)
)

case_defs = [
    ("A", "Correct / low uncertainty", case_A),
    ("B", "Error captured / deferred", case_B),
    ("C", "Reduced EF / wide interval", case_C),
    ("D", "Borderline / threshold crossing", case_D),
]

rows = []
for tag, title, sub in case_defs:
    if len(sub) == 0:
        print(f"[WARN] no case found for {tag}: {title}")
        continue
    row = sub.iloc[0]
    rows.append((tag, title, row))

    print(f"\n{tag}. {title}")
    cols = [
        "case_id", "video_path",
        "gt_ef", "pred_ef", "u2_lower", "u2_upper",
        "u2_width_tmp", "abs_err_ef_tmp",
        "gt_edv", "pred_edv", "gt_esv", "pred_esv",
        "pred_ed_index", "pred_es_index",
        "dominant_uncertainty_source",
    ]
    print(row[[c for c in cols if c in df.columns]].to_string())

if not rows:
    raise SystemExit("no cases selected")

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
axes = axes.ravel()

for ax, (tag, title, row) in zip(axes, rows):
    curve = parse_arr(row["volume_curve_json"])
    edw = parse_arr(row["ed_weights_json"])
    esw = parse_arr(row["es_weights_json"])

    T = max(len(curve), len(edw), len(esw))
    x = np.arange(T)

    # left axis: volume curve
    lines = []
    labels = []

    if len(curve) == T and T > 0:
        l1, = ax.plot(x, curve, linewidth=2, label="Volume curve")
        lines.append(l1)
        labels.append("Volume curve")

    ax.set_ylabel("Predicted volume")
    ax.set_xlabel("Frame index")
    ax.grid(True, alpha=0.25)

    # right axis: ED/ES weights
    ax2 = ax.twinx()
    ax2.set_ylabel("ED/ES weight")
    ax2.set_ylim(-0.02, 1.05)

    if len(edw) == T and T > 0:
        edw_norm = edw / (np.max(edw) + 1e-8)
        l2, = ax2.plot(x, edw_norm, linestyle="--", linewidth=1.8, label="ED weight")
        lines.append(l2)
        labels.append("ED weight")

    if len(esw) == T and T > 0:
        esw_norm = esw / (np.max(esw) + 1e-8)
        l3, = ax2.plot(x, esw_norm, linestyle=":", linewidth=2.0, label="ES weight")
        lines.append(l3)
        labels.append("ES weight")

    # predicted ED/ES frame markers
    if "pred_ed_index" in row and pd.notna(row["pred_ed_index"]):
        ax.axvline(float(row["pred_ed_index"]), linestyle="--", alpha=0.45)
    if "pred_es_index" in row and pd.notna(row["pred_es_index"]):
        ax.axvline(float(row["pred_es_index"]), linestyle=":", alpha=0.45)

    gt = float(row["gt_ef"])
    pred = float(row["pred_ef"])
    lo = float(row["u2_lower"])
    hi = float(row["u2_upper"])
    width = hi - lo
    src = str(row["dominant_uncertainty_source"])

    # paper-friendly source names
    src_map = {
        "geometry": "measurement-consistency",
        "clip_sampling": "clip-sampling",
        "gp_dynamic": "GP dynamic",
        "large_volume": "large-volume",
        "branch_disagreement": "branch disagreement",
    }
    src_show = src_map.get(src, src)

    ax.set_title(f"{tag}. {title}", loc="left", fontsize=11)

    info = (
        f"GT EF: {gt:.1f}%\n"
        f"Pred EF: {pred:.1f}%\n"
        f"U2: [{lo:.1f}, {hi:.1f}]\n"
        f"Width: {width:.1f}\n"
        f"Source: {src_show}"
    )

    ax.text(
        0.02, 0.05, info,
        transform=ax.transAxes,
        fontsize=8.5,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="0.7"),
    )

    # unified legend: upper right
    ax.legend(lines, labels, loc="upper right", fontsize=8, frameon=True)

# hide unused axes if any
for j in range(len(rows), len(axes)):
    axes[j].axis("off")

plt.tight_layout()

out_png = FIG_DIR / "fig_case_visualization_noleak_alpha005_v2.png"
out_pdf = FIG_DIR / "fig_case_visualization_noleak_alpha005_v2.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")

print("\nsaved:", out_png)
print("saved:", out_pdf)
#生成了一个 包含四个子图的图像，每个子图展示了一个特定案例的预测体积曲线、ED/ES权重以及相关信息。图像被保存为PNG和PDF格式，文件名为"fig_case_visualization_noleak_alpha005_v2.png"和"fig_case_visualization_noleak_alpha005_v2.pdf"，保存在指定的FIG_DIR目录下。