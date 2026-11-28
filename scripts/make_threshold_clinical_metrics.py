import numpy as np
import pandas as pd
from pathlib import Path

RUN = "stage2_tim_v2_one_shot_tracing_fixed"
p = Path(f"outputs/{RUN}/uq/gp_multisource_conformal_test_noleak_alpha005.csv")
out = Path(f"outputs/{RUN}/paper_figs_tim_final_v3_endpoint")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(p)

def find_col(cands):
    lower = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    raise KeyError(cands)

gt_col = find_col(["gt_ef", "EF", "reference_ef"])
pred_col = find_col(["pred_ef", "ef_pred"])
lo_col = find_col(["u2_lower", "U2_lower", "ef_u2_lower", "lower"])
hi_col = find_col(["u2_upper", "U2_upper", "ef_u2_upper", "upper"])

gt = pd.to_numeric(df[gt_col], errors="coerce").to_numpy(float)
pred = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(float)
lo = pd.to_numeric(df[lo_col], errors="coerce").to_numpy(float)
hi = pd.to_numeric(df[hi_col], errors="coerce").to_numpy(float)

rows = []

for tau in [40, 50]:
    gt_pos = gt < tau
    pred_pos = hi < tau
    pred_neg = lo >= tau
    actionable = pred_pos | pred_neg

    tp = np.sum(actionable & pred_pos & gt_pos)
    fp = np.sum(actionable & pred_pos & (~gt_pos))
    tn = np.sum(actionable & pred_neg & (~gt_pos))
    fn = np.sum(actionable & pred_neg & gt_pos)

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    defer = 1 - np.mean(actionable)
    miss = fn / max(tp + fn, 1)

    rows.append({
        "Threshold": f"EF {tau}%",
        "Actionable n": int(np.sum(actionable)),
        "Deferred n": int(np.sum(~actionable)),
        "Defer rate (%)": round(defer * 100, 2),
        "Actionable accuracy (%)": round(acc * 100, 2),
        "Sensitivity (%)": round(sensitivity * 100, 2),
        "Specificity (%)": round(specificity * 100, 2),
        "PPV (%)": round(ppv * 100, 2),
        "NPV (%)": round(npv * 100, 2),
        "Miss rate (%)": round(miss * 100, 2),
    })

tab = pd.DataFrame(rows)
tab.to_csv(out / "table_threshold_clinical_metrics.csv", index=False)

print(tab.to_string(index=False))
print("saved:", out / "table_threshold_clinical_metrics.csv")