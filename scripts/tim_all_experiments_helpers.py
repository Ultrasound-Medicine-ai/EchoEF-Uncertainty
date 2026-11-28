import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


METRIC_KEYS = [
    "MAE_EDV", "MAE_ESV", "MAE_SV", "MAE_EF",
    "EF_lt_40_MAE", "EF_40_50_MAE", "EF_ge_50_MAE",
    "HFrEF_miss_rate", "borderline_to_normal_rate",
    "EF_bucket_accuracy",
    "EF_interval_coverage", "mean_EF_interval_width",
    "interval_cross_40_rate", "interval_cross_50_rate",
    "EF_interval_coverage_low", "EF_interval_coverage_mid", "EF_interval_coverage_preserved",
]


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(cfg, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print("[saved]", path)


def find_col(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lower:
            return lower[c.lower()]
    return None


def make_struct_configs(args):
    base = load_yaml(args.base_config)
    out_dir = Path(args.config_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def common(run_name):
        cfg = json.loads(json.dumps(base))
        cfg["experiment"]["run_name"] = run_name
        cfg["output_dir"] = f"outputs/{run_name}"

        cfg["train"]["epochs"] = args.epochs
        cfg["train"]["warmup_epochs"] = 10

        cfg["data"]["batch_size"] = args.batch_size
        cfg["train"]["batch_size"] = args.batch_size
        cfg["data"]["num_workers"] = args.num_workers
        cfg["data"]["eval_num_clips"] = args.train_eval_clips

        cfg["model"]["use_lora"] = False
        cfg["model"]["phase_attention_mode"] = "none"
        cfg["model"]["phase_bias_learnable"] = False

        cfg["loss"]["lowef_risk_start_epoch"] = 200
        cfg["loss"]["lowef_risk_ramp_epochs"] = 50

        if "phase_curriculum" in cfg["train"]:
            cfg["train"]["phase_curriculum"]["gt_warmup_epochs"] = 50
            cfg["train"]["phase_curriculum"]["dropout_ramp_epochs"] = 100
            cfg["train"]["phase_curriculum"]["final_dropout_prob"] = 1.0

        if "phase_selection_temperature" in cfg["train"]:
            cfg["train"]["phase_selection_temperature"]["start"] = 2.0
            cfg["train"]["phase_selection_temperature"]["end"] = 0.8
            cfg["train"]["phase_selection_temperature"]["warmup_epochs"] = 50
            cfg["train"]["phase_selection_temperature"]["ramp_epochs"] = 150

        return cfg

    runs = {
        "pooled": "stage2_struct_ablation_pooled_only_300ep",
        "curve": "stage2_struct_ablation_curve_only_300ep",
        "no_endpoint": "stage2_struct_ablation_full_no_endpoint_300ep",
    }

    cfg = common(runs["pooled"])
    cfg["model"]["decoder_type"] = "pooled"
    cfg["model"]["use_hybrid_gate"] = False
    cfg["model"]["enable_self_localization"] = False
    cfg["loss"]["phase_ce_weight"] = 0.0
    cfg["loss"]["curve_edv_weight"] = 0.0
    cfg["loss"]["curve_esv_weight"] = 0.0
    cfg["loss"]["curve_smooth_weight"] = 0.0
    cfg["loss"]["branch_consistency_weight"] = 0.0
    cfg["loss"]["self_endpoint_weight"] = 0.0
    save_yaml(cfg, out_dir / f"{runs['pooled']}.yaml")

    cfg = common(runs["curve"])
    cfg["model"]["decoder_type"] = "curve"
    cfg["model"]["use_hybrid_gate"] = False
    cfg["model"]["enable_self_localization"] = False
    cfg["loss"]["phase_ce_weight"] = 0.0
    cfg["loss"]["curve_edv_weight"] = 0.15
    cfg["loss"]["curve_esv_weight"] = 0.15
    cfg["loss"]["curve_smooth_weight"] = 0.02
    cfg["loss"]["branch_consistency_weight"] = 0.0
    cfg["loss"]["self_endpoint_weight"] = 0.0
    save_yaml(cfg, out_dir / f"{runs['curve']}.yaml")

    cfg = common(runs["no_endpoint"])
    cfg["model"]["decoder_type"] = "hybrid"
    cfg["model"]["use_hybrid_gate"] = True
    cfg["model"]["enable_self_localization"] = False
    cfg["loss"]["phase_ce_weight"] = 0.2
    cfg["loss"]["curve_edv_weight"] = 0.15
    cfg["loss"]["curve_esv_weight"] = 0.15
    cfg["loss"]["curve_smooth_weight"] = 0.02
    cfg["loss"]["branch_consistency_weight"] = 0.02
    cfg["loss"]["self_endpoint_weight"] = 0.0
    save_yaml(cfg, out_dir / f"{runs['no_endpoint']}.yaml")

    for run in runs.values():
        cfg = load_yaml(out_dir / f"{run}.yaml")
        cfg["data"]["batch_size"] = args.eval_batch_size
        cfg["train"]["batch_size"] = args.eval_batch_size
        cfg["data"]["num_workers"] = args.eval_num_workers
        cfg["data"]["eval_num_clips"] = args.test_eval_clips
        save_yaml(cfg, out_dir / f"{run}_eval_bs{args.eval_batch_size}_w{args.eval_num_workers}.yaml")

    with open(out_dir / "struct_ablation_runs.json", "w") as f:
        json.dump(runs, f, indent=2)
    print("[saved]", out_dir / "struct_ablation_runs.json")


def read_metrics_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r") as f:
        return json.load(f)


def row_from_metrics(method, run_name, metrics_path, pooled="", curve="", endpoint="", gate=""):
    m = read_metrics_json(metrics_path)
    row = {
        "Method": method,
        "run_name": run_name,
        "metrics_path": str(metrics_path),
        "Pooled": pooled,
        "Curve": curve,
        "Endpoint": endpoint,
        "Gate": gate,
        "available": m is not None,
    }
    for k in METRIC_KEYS:
        row[k] = None if m is None else m.get(k, None)
    return row


def numeric_feature_matrix(df, gt_col, pred_col):

    preferred = [
        "branch_disagreement", "self_curve_disagreement", "phase_attention_entropy",
        "phase_confidence", "uncertainty_difficulty", "volume_curve_range",
        "volume_curve_smoothness", "hybrid_gate_edv", "hybrid_gate_esv",
        "localization_gate_edv", "localization_gate_esv", "spatial_entropy",
        "raw_uncertainty", "pred_uncertainty", "clip_std_ef", "multi_clip_std_ef",
        "pred_edv", "pred_esv", "pred_sv", "pred_ef",
        "pooled_edv", "pooled_esv", "pooled_ef",
        "curve_edv", "curve_esv", "curve_ef",
        "clip_ef_std", "clip_edv_std", "clip_esv_std",
        "sigma_ef", "ed_weight_entropy", "es_weight_entropy",
    ]

    cols = []
    for c in preferred:
        if c in df.columns and c not in cols:
            cols.append(c)



    if pred_col not in cols:
        cols.append(pred_col)

    X = []
    used = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.5:
            continue
        vals = s.to_numpy(float)
        med = np.nanmedian(vals)
        vals = np.where(np.isfinite(vals), vals, med)
        X.append(vals)
        used.append(c)

    if len(X) == 0:
        pred = pd.to_numeric(df[pred_col], errors="coerce").fillna(0).to_numpy(float)
        X = [pred]
        used = [pred_col]

    X = np.vstack(X).T.astype(float)
    return X, used


def standardize_fit(X):
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd < 1e-6] = 1.0
    return mu, sd


def standardize_apply(X, mu, sd):
    return (X - mu) / sd


def ridge_fit(X, y, lam=1.0):
    X1 = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
    A = X1.T @ X1 + lam * np.eye(X1.shape[1])
    A[0, 0] -= lam
    b = X1.T @ y
    return np.linalg.solve(A, b)


def ridge_pred(X, beta):
    X1 = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
    return X1 @ beta


def nested_conformal(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(args.val_csv)
    test = pd.read_csv(args.test_csv)

    gt_col = find_col(val, ["gt_ef", "EF", "ef", "true_ef", "label_ef", "LVEF"])
    pred_col = find_col(val, ["pred_ef", "pred_EF", "ef_pred", "prediction_ef"])
    if gt_col is None or pred_col is None:
        raise RuntimeError("Cannot find EF ground-truth / prediction columns in VAL predictions.")

    gt_col_test = find_col(test, [gt_col, "gt_ef", "EF", "ef", "true_ef", "label_ef", "LVEF"])
    pred_col_test = find_col(test, [pred_col, "pred_ef", "pred_EF", "ef_pred", "prediction_ef"])
    if gt_col_test is None or pred_col_test is None:
        raise RuntimeError("Cannot find EF ground-truth / prediction columns in TEST predictions.")

    val = val.copy()
    val["_gt"] = pd.to_numeric(val[gt_col], errors="coerce")
    val["_pred"] = pd.to_numeric(val[pred_col], errors="coerce")
    val = val[np.isfinite(val["_gt"]) & np.isfinite(val["_pred"])].reset_index(drop=True)

    test = test.copy()
    test["_gt"] = pd.to_numeric(test[gt_col_test], errors="coerce")
    test["_pred"] = pd.to_numeric(test[pred_col_test], errors="coerce")
    test = test[np.isfinite(test["_gt"]) & np.isfinite(test["_pred"])].reset_index(drop=True)

    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(val))
    rng.shuffle(idx)
    n_fit = max(10, int(len(idx) * args.fit_ratio))
    fit_idx = idx[:n_fit]
    cal_idx = idx[n_fit:]

    X_val, used_features = numeric_feature_matrix(val, "_gt", "_pred")
    X_test, _ = numeric_feature_matrix(test, "_gt", "_pred")

    # 对齐 test 特征列：用 val 的 used_features 重新构造
    X_test_cols = []
    for c in used_features:
        if c in test.columns:
            s = pd.to_numeric(test[c], errors="coerce")
        elif c == "_pred":
            s = test["_pred"]
        else:
            s = pd.Series(np.nan, index=test.index)
        vals = s.to_numpy(float)
        med = np.nanmedian(vals)
        if not np.isfinite(med):
            med = 0.0
        vals = np.where(np.isfinite(vals), vals, med)
        X_test_cols.append(vals)
    X_test = np.vstack(X_test_cols).T.astype(float)

    mu, sd = standardize_fit(X_val[fit_idx])
    X_fit = standardize_apply(X_val[fit_idx], mu, sd)
    X_cal = standardize_apply(X_val[cal_idx], mu, sd)
    X_te = standardize_apply(X_test, mu, sd)

    resid_fit = np.abs(val.loc[fit_idx, "_gt"].to_numpy(float) - val.loc[fit_idx, "_pred"].to_numpy(float))
    y_fit = np.log(resid_fit + 1e-3)

    beta = ridge_fit(X_fit, y_fit, lam=args.ridge_lambda)

    sigma_cal = np.exp(ridge_pred(X_cal, beta))
    sigma_te = np.exp(ridge_pred(X_te, beta))

    sigma_cal = np.clip(sigma_cal, 0.5, 50.0)
    sigma_te = np.clip(sigma_te, 0.5, 50.0)

    resid_cal = np.abs(val.loc[cal_idx, "_gt"].to_numpy(float) - val.loc[cal_idx, "_pred"].to_numpy(float))
    scores = resid_cal / sigma_cal

    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - args.alpha)) / max(n, 1))
    try:
        q_hat = float(np.quantile(scores, q_level, method="higher"))
    except TypeError:
        q_hat = float(np.quantile(scores, q_level, interpolation="higher"))

    gt = test["_gt"].to_numpy(float)
    pred = test["_pred"].to_numpy(float)
    half_width = q_hat * sigma_te
    lower = pred - half_width
    upper = pred + half_width

    covered = (gt >= lower) & (gt <= upper)

    out = test.copy()
    out["nested_lower_ef"] = lower
    out["nested_upper_ef"] = upper
    out["nested_interval_width"] = upper - lower
    out["nested_covered"] = covered.astype(int)

    csv_path = out_dir / f"nested_conformal_alpha{args.alpha:.3f}.csv"
    out.to_csv(csv_path, index=False)

    metrics = {
        "alpha": args.alpha,
        "seed": args.seed,
        "fit_ratio": args.fit_ratio,
        "n_val": int(len(val)),
        "n_fit": int(len(fit_idx)),
        "n_cal": int(len(cal_idx)),
        "n_test": int(len(test)),
        "q_hat": q_hat,
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(upper - lower)),
        "median_width": float(np.median(upper - lower)),
        "feature_count": int(len(used_features)),
        "features": used_features,
    }

    metrics_path = out_dir / f"nested_conformal_metrics_alpha{args.alpha:.3f}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("[saved]", csv_path)
    print("[saved]", metrics_path)
    print(json.dumps(metrics, indent=2))


def triage_from_interval(args):
    df = pd.read_csv(args.interval_csv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_col = find_col(df, ["_gt", "gt_ef", "EF", "ef", "true_ef", "label_ef", "LVEF"])
    pred_col = find_col(df, ["_pred", "pred_ef", "pred_EF", "ef_pred", "prediction_ef"])
    lower_col = find_col(df, ["nested_lower_ef", "lower_ef", "ef_lower", "lower"])
    upper_col = find_col(df, ["nested_upper_ef", "upper_ef", "ef_upper", "upper"])

    if gt_col is None or pred_col is None or lower_col is None or upper_col is None:
        raise RuntimeError("Cannot find gt/pred/lower/upper columns for triage.")

    gt = pd.to_numeric(df[gt_col], errors="coerce").to_numpy(float)
    pred = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(float)
    lo = pd.to_numeric(df[lower_col], errors="coerce").to_numpy(float)
    hi = pd.to_numeric(df[upper_col], errors="coerce").to_numpy(float)

    rows = []
    for thr in args.thresholds:
        valid = np.isfinite(gt) & np.isfinite(pred) & np.isfinite(lo) & np.isfinite(hi)
        overlap = valid & (lo <= thr) & (hi >= thr)
        actionable = valid & (~overlap)

        y_true = gt < thr
        y_pred = hi < thr

        tp = int(np.sum(actionable & y_true & y_pred))
        tn = int(np.sum(actionable & (~y_true) & (~y_pred)))
        fp = int(np.sum(actionable & (~y_true) & y_pred))
        fn = int(np.sum(actionable & y_true & (~y_pred)))

        denom = max(int(np.sum(actionable)), 1)
        pos = max(tp + fn, 1)
        neg = max(tn + fp, 1)

        rows.append({
            "threshold": thr,
            "n_total": int(np.sum(valid)),
            "actionable_n": int(np.sum(actionable)),
            "deferred_n": int(np.sum(overlap)),
            "defer_rate": float(np.sum(overlap) / max(np.sum(valid), 1)),
            "accuracy": float((tp + tn) / denom),
            "sensitivity": float(tp / pos),
            "specificity": float(tn / neg),
            "PPV": float(tp / max(tp + fp, 1)),
            "NPV": float(tn / max(tn + fn, 1)),
            "miss_rate": float(fn / pos),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        })

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "table_clinical_triage_full.csv", index=False)

    with open(out_dir / "table_clinical_triage_full.json", "w") as f:
        json.dump(rows, f, indent=2)

    print("[saved]", out_dir / "table_clinical_triage_full.csv")
    print(out.to_string(index=False))


def mimic_audit(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = args.mimic_csv
    if path is None or not Path(path).exists():
        guesses = list(Path("outputs").glob("**/*mimic*/*.csv")) + list(Path("outputs").glob("**/*MIMIC*/*.csv"))
        path = str(guesses[0]) if guesses else None

    if path is None:
        summary = [{"status": "missing", "message": "No MIMIC csv found. Set MIMIC_AUDIT_CSV=/path/to/mimic_metadata_or_predictions.csv"}]
        pd.DataFrame(summary).to_csv(out_dir / "table_mimic_split_preprocessing_audit.csv", index=False)
        with open(out_dir / "table_mimic_patient_overlap_check.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("[WARN] No MIMIC csv found.")
        return

    df = pd.read_csv(path)
    patient_col = find_col(df, ["patient_id", "subject_id", "hadm_id", "stay_id", "dicom_id_patient"])
    split_col = find_col(df, ["split", "cal_test_split", "subset", "partition"])
    frame_col = find_col(df, ["num_frames", "n_frames", "frames"])
    fps_col = find_col(df, ["fps", "frame_rate"])
    width_col = find_col(df, ["width", "video_width"])
    height_col = find_col(df, ["height", "video_height"])

    n_videos = len(df)
    n_patients = int(df[patient_col].nunique()) if patient_col else None

    rows = [{
        "source_csv": path,
        "n_videos": n_videos,
        "n_patients": n_patients,
        "patient_col": patient_col,
        "split_col": split_col,
        "frame_count_mean": float(pd.to_numeric(df[frame_col], errors="coerce").mean()) if frame_col else None,
        "frame_count_median": float(pd.to_numeric(df[frame_col], errors="coerce").median()) if frame_col else None,
        "fps_mean": float(pd.to_numeric(df[fps_col], errors="coerce").mean()) if fps_col else None,
        "width_mode": str(df[width_col].mode().iloc[0]) if width_col and len(df[width_col].mode()) else None,
        "height_mode": str(df[height_col].mode().iloc[0]) if height_col and len(df[height_col].mode()) else None,
        "missing_labels_rows": int(df.isna().sum(axis=1).gt(0).sum()),
    }]

    overlap = []
    if patient_col and split_col:
        splits = df[split_col].astype(str).str.lower()
        cal_mask = splits.str.contains("cal")
        test_mask = splits.str.contains("test")
        cal_pat = set(df.loc[cal_mask, patient_col].dropna().astype(str))
        test_pat = set(df.loc[test_mask, patient_col].dropna().astype(str))
        inter = sorted(cal_pat & test_pat)
        overlap.append({
            "calibration_patients": len(cal_pat),
            "test_patients": len(test_pat),
            "patient_overlap_n": len(inter),
            "patient_overlap_examples": ";".join(inter[:20]),
        })
    else:
        overlap.append({
            "calibration_patients": None,
            "test_patients": None,
            "patient_overlap_n": None,
            "patient_overlap_examples": "missing patient_col or split_col",
        })

    pd.DataFrame(rows).to_csv(out_dir / "table_mimic_split_preprocessing_audit.csv", index=False)
    pd.DataFrame(overlap).to_csv(out_dir / "table_mimic_patient_overlap_check.csv", index=False)
    print("[saved]", out_dir / "table_mimic_split_preprocessing_audit.csv")
    print("[saved]", out_dir / "table_mimic_patient_overlap_check.csv")


def complexity(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(ckpt, dict):
        state = ckpt.get("state_dict") or ckpt.get("model") or ckpt.get("model_state_dict") or ckpt
    else:
        state = ckpt

    n_tensors = 0
    n_params = 0
    for k, v in state.items():
        if hasattr(v, "numel"):
            n_tensors += 1
            n_params += int(v.numel())

    row = {
        "run_name": args.run,
        "checkpoint": args.checkpoint,
        "n_tensors": n_tensors,
        "parameters_from_checkpoint": n_params,
        "parameters_million": n_params / 1e6,
        "gpu": args.gpu,
        "note": "Parameter count is counted from checkpoint tensors; trainable parameter count requires model instantiation."
    }

    pd.DataFrame([row]).to_csv(out_dir / "table_model_complexity.csv", index=False)
    with open(out_dir / "table_model_complexity.json", "w") as f:
        json.dump(row, f, indent=2)
    print("[saved]", out_dir / "table_model_complexity.csv")


def collect(args):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_suffix = args.eval_suffix

    rows = []
    rows.append(row_from_metrics(
        "Pooled only", "stage2_struct_ablation_pooled_only_300ep",
        Path("outputs/stage2_struct_ablation_pooled_only_300ep/checkpoints") / eval_suffix / "metrics.json",
        "✓", "✗", "✗", "✗"
    ))
    rows.append(row_from_metrics(
        "Curve only", "stage2_struct_ablation_curve_only_300ep",
        Path("outputs/stage2_struct_ablation_curve_only_300ep/checkpoints") / eval_suffix / "metrics.json",
        "✗", "✓", "✗", "✗"
    ))
    rows.append(row_from_metrics(
        "Full w/o endpoint", "stage2_struct_ablation_full_no_endpoint_300ep",
        Path("outputs/stage2_struct_ablation_full_no_endpoint_300ep/checkpoints") / eval_suffix / "metrics.json",
        "✓", "✓", "✗", "✓"
    ))
    rows.append(row_from_metrics(
        "Full structured fusion", args.full_run,
        Path("outputs") / args.full_run / "checkpoints" / args.full_eval_suffix / "metrics.json",
        "✓", "✓", "✓", "✓"
    ))

    struct_df = pd.DataFrame(rows)
    struct_df.to_csv(out_dir / "structural_ablation_all_metrics.csv", index=False)

    nested_path = Path("outputs") / args.full_run / "uq_nested" / "nested_conformal_metrics_alpha0.050.json"
    nested = read_metrics_json(nested_path)
    if nested is None:
        nested = {"available": False, "metrics_path": str(nested_path)}
    else:
        nested["available"] = True
        nested["metrics_path"] = str(nested_path)

    triage_path = Path("outputs") / args.full_run / "clinical_triage_nested" / "table_clinical_triage_full.csv"
    triage_df = pd.read_csv(triage_path) if triage_path.exists() else pd.DataFrame([{"available": False, "metrics_path": str(triage_path)}])

    mimic_audit_path = Path("outputs") / args.full_run / "mimic_audit_auto" / "table_mimic_split_preprocessing_audit.csv"
    mimic_df = pd.read_csv(mimic_audit_path) if mimic_audit_path.exists() else pd.DataFrame([{"available": False, "metrics_path": str(mimic_audit_path)}])

    complexity_path = Path("outputs") / args.full_run / "complexity_auto" / "table_model_complexity.csv"
    complexity_df = pd.read_csv(complexity_path) if complexity_path.exists() else pd.DataFrame([{"available": False, "metrics_path": str(complexity_path)}])

    all_json = {
        "structural_ablation": rows,
        "nested_conformal": nested,
        "triage_rows": triage_df.to_dict(orient="records"),
        "mimic_audit_rows": mimic_df.to_dict(orient="records"),
        "complexity_rows": complexity_df.to_dict(orient="records"),
    }

    with open(out_dir / "all_experiment_results.json", "w") as f:
        json.dump(all_json, f, indent=2)

    with open(out_dir / "all_experiment_results.md", "w") as f:
        f.write("# TIM Remaining Experiments Summary\n\n")

        f.write("## Structural ablation\n\n")
        paper_cols = [
            "Method", "Pooled", "Curve", "Endpoint", "Gate",
            "MAE_EDV", "MAE_ESV", "MAE_SV", "MAE_EF",
            "EF_bucket_accuracy", "HFrEF_miss_rate", "borderline_to_normal_rate", "available"
        ]
        f.write(struct_df[paper_cols].to_markdown(index=False))
        f.write("\n\n")

        f.write("## Nested conformal calibration\n\n")
        f.write(pd.DataFrame([nested]).to_markdown(index=False))
        f.write("\n\n")

        f.write("## Clinical triage\n\n")
        f.write(triage_df.to_markdown(index=False))
        f.write("\n\n")

        f.write("## MIMIC audit\n\n")
        f.write(mimic_df.to_markdown(index=False))
        f.write("\n\n")

        f.write("## Model complexity\n\n")
        f.write(complexity_df.to_markdown(index=False))
        f.write("\n")

    try:
        with pd.ExcelWriter(out_dir / "all_experiment_results.xlsx") as writer:
            struct_df.to_excel(writer, sheet_name="struct_ablation", index=False)
            pd.DataFrame([nested]).to_excel(writer, sheet_name="nested_conformal", index=False)
            triage_df.to_excel(writer, sheet_name="clinical_triage", index=False)
            mimic_df.to_excel(writer, sheet_name="mimic_audit", index=False)
            complexity_df.to_excel(writer, sheet_name="complexity", index=False)
        print("[saved]", out_dir / "all_experiment_results.xlsx")
    except Exception as e:
        print("[WARN] xlsx not saved:", e)

    print("[saved]", out_dir / "all_experiment_results.md")
    print("[saved]", out_dir / "all_experiment_results.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("make_struct_configs")
    p.add_argument("--base_config", required=True)
    p.add_argument("--config_dir", default="configs/structure_ablation")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--train_eval_clips", type=int, default=1)
    p.add_argument("--test_eval_clips", type=int, default=10)
    p.add_argument("--eval_batch_size", type=int, default=4)
    p.add_argument("--eval_num_workers", type=int, default=4)
    p.set_defaults(func=make_struct_configs)

    p = sub.add_parser("nested")
    p.add_argument("--val_csv", required=True)
    p.add_argument("--test_csv", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fit_ratio", type=float, default=0.5)
    p.add_argument("--ridge_lambda", type=float, default=1.0)
    p.set_defaults(func=nested_conformal)

    p = sub.add_parser("triage")
    p.add_argument("--interval_csv", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--thresholds", type=float, nargs="+", default=[40.0, 50.0])
    p.set_defaults(func=triage_from_interval)

    p = sub.add_parser("mimic_audit")
    p.add_argument("--mimic_csv", default=None)
    p.add_argument("--output_dir", required=True)
    p.set_defaults(func=mimic_audit)

    p = sub.add_parser("complexity")
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--gpu", default="NVIDIA A30 24GB")
    p.set_defaults(func=complexity)

    p = sub.add_parser("collect")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--full_run", default="stage2_ablation_no_lora_no_phase_bias")
    p.add_argument("--full_eval_suffix", default="eval_test_10clips_best_mae_bs4_w4")
    p.add_argument("--eval_suffix", default="eval_test_10clips_best_mae_bs4_w4")
    p.set_defaults(func=collect)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
