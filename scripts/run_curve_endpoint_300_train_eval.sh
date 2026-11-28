#!/usr/bin/env bash
set -euo pipefail

cd /mnt/tim

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

TRAIN_BS="${TRAIN_BS:-8}"
TRAIN_WORKERS="${TRAIN_WORKERS:-8}"
EVAL_BS="${EVAL_BS:-4}"
EVAL_WORKERS="${EVAL_WORKERS:-4}"
EVAL_CLIPS="${EVAL_CLIPS:-10}"
FORCE_TRAIN="${FORCE_TRAIN:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"

CURVE_RUN="stage2_struct_ablation_curve_only_300"
ENDPOINT_RUN="stage2_struct_ablation_endpoint_only_300"

echo "============================================================"
echo "[INFO] TIM structural ablation 300-epoch runner"
echo "[INFO] TRAIN_BS=${TRAIN_BS}, TRAIN_WORKERS=${TRAIN_WORKERS}"
echo "[INFO] EVAL_BS=${EVAL_BS}, EVAL_WORKERS=${EVAL_WORKERS}, EVAL_CLIPS=${EVAL_CLIPS}"
echo "[INFO] FORCE_TRAIN=${FORCE_TRAIN}, FORCE_EVAL=${FORCE_EVAL}"
echo "============================================================"

echo
echo "[INFO] Current GPU status:"
nvidia-smi || true

echo
echo "[INFO] Existing train/eval processes:"
ps -ef | grep -E "train_stage2_measurement|evaluate_stage2" | grep -v grep || true

echo
echo "[STEP 1] Generate curve-only and endpoint-only 300 configs"

python - <<PY
import copy
import json
import yaml
from pathlib import Path

train_bs = int("${TRAIN_BS}")
train_workers = int("${TRAIN_WORKERS}")
eval_bs = int("${EVAL_BS}")
eval_workers = int("${EVAL_WORKERS}")
eval_clips = int("${EVAL_CLIPS}")

base_candidates = [
    Path("configs/lora_phase_ablation/stage2_ablation_no_lora_no_phase_bias.yaml"),
    Path("outputs/stage2_ablation_no_lora_no_phase_bias/config.yaml"),
]

base_path = None
for p in base_candidates:
    if p.exists():
        base_path = p
        break

if base_path is None:
    raise FileNotFoundError(
        "Cannot find final no-LoRA/no-phase-bias base config. Expected one of:\\n"
        + "\\n".join(str(p) for p in base_candidates)
    )

base = yaml.safe_load(open(base_path, "r"))

out_dir = Path("configs/structure_ablation")
out_dir.mkdir(parents=True, exist_ok=True)


def apply_common_train(cfg, run_name):
    cfg["experiment"]["run_name"] = run_name
    cfg["output_dir"] = f"outputs/{run_name}"

    # 300-epoch formal structural ablation
    cfg["train"]["epochs"] = 300
    cfg["train"]["warmup_epochs"] = 10

    # A30 24GB default
    cfg["data"]["batch_size"] = train_bs
    cfg["train"]["batch_size"] = train_bs
    cfg["data"]["num_workers"] = train_workers

    # Validation during training uses 1 clip for speed.
    # Final TEST evaluation uses 10 clips via a separate eval config.
    cfg["data"]["eval_num_clips"] = 1

    # Final adopted model family: no LoRA / no phase bias
    cfg["model"]["use_lora"] = False
    cfg["model"]["phase_attention_mode"] = "none"
    cfg["model"]["phase_bias_learnable"] = False

    # Formal 300-epoch low-EF risk schedule
    cfg["loss"]["lowef_risk_start_epoch"] = 200
    cfg["loss"]["lowef_risk_ramp_epochs"] = 50

    # Formal 300-epoch curriculum
    if "phase_curriculum" in cfg["train"]:
        cfg["train"]["phase_curriculum"]["enabled"] = True
        cfg["train"]["phase_curriculum"]["gt_warmup_epochs"] = 50
        cfg["train"]["phase_curriculum"]["dropout_ramp_epochs"] = 100
        cfg["train"]["phase_curriculum"]["final_dropout_prob"] = 1.0

    if "phase_selection_temperature" in cfg["train"]:
        cfg["train"]["phase_selection_temperature"]["enabled"] = True
        cfg["train"]["phase_selection_temperature"]["start"] = 2.0
        cfg["train"]["phase_selection_temperature"]["end"] = 0.8
        cfg["train"]["phase_selection_temperature"]["warmup_epochs"] = 50
        cfg["train"]["phase_selection_temperature"]["ramp_epochs"] = 150

    return cfg


def write_train_and_eval_configs(cfg, run_name):
    train_path = out_dir / f"{run_name}.yaml"
    yaml.safe_dump(cfg, open(train_path, "w"), sort_keys=False, allow_unicode=True)

    eval_cfg = copy.deepcopy(cfg)
    eval_cfg["data"]["batch_size"] = eval_bs
    eval_cfg["train"]["batch_size"] = eval_bs
    eval_cfg["data"]["num_workers"] = eval_workers
    eval_cfg["data"]["eval_num_clips"] = eval_clips

    eval_path = out_dir / f"{run_name}_eval_bs{eval_bs}_w{eval_workers}.yaml"
    yaml.safe_dump(eval_cfg, open(eval_path, "w"), sort_keys=False, allow_unicode=True)

    print(f"[CONFIG] saved train: {train_path}")
    print(f"[CONFIG] saved eval : {eval_path}")


# ------------------------------------------------------------
# Curve only
# ------------------------------------------------------------
curve_run = "${CURVE_RUN}"
cfg = apply_common_train(copy.deepcopy(base), curve_run)

cfg["model"]["decoder_type"] = "curve"
cfg["model"]["use_hybrid_gate"] = False
cfg["model"]["enable_self_localization"] = False

cfg["loss"]["phase_ce_weight"] = 0.0
cfg["loss"]["curve_edv_weight"] = 0.15
cfg["loss"]["curve_esv_weight"] = 0.15
cfg["loss"]["curve_smooth_weight"] = 0.02
cfg["loss"]["branch_consistency_weight"] = 0.0
cfg["loss"]["self_endpoint_weight"] = 0.0

write_train_and_eval_configs(cfg, curve_run)


# ------------------------------------------------------------
# Endpoint only / endpoint-aware evidence only
# ------------------------------------------------------------
endpoint_run = "${ENDPOINT_RUN}"
cfg = apply_common_train(copy.deepcopy(base), endpoint_run)

# Current code supports pooled / curve / hybrid.
# There is no native decoder_type: endpoint, so this config isolates
# endpoint-aware self-localization as far as possible without code changes.
cfg["model"]["decoder_type"] = "curve"
cfg["model"]["use_hybrid_gate"] = False
cfg["model"]["enable_self_localization"] = True
cfg["model"]["localization_gate_init_bias"] = -1.5

# Disable curve numeric auxiliary losses and branch consistency.
# Keep endpoint/self-localization and phase supervision.
cfg["loss"]["phase_ce_weight"] = 0.2
cfg["loss"]["curve_edv_weight"] = 0.0
cfg["loss"]["curve_esv_weight"] = 0.0
cfg["loss"]["curve_smooth_weight"] = 0.0
cfg["loss"]["branch_consistency_weight"] = 0.0
cfg["loss"]["self_endpoint_weight"] = 0.25

write_train_and_eval_configs(cfg, endpoint_run)

print(f"[CONFIG] base config: {base_path}")
PY


echo
echo "[STEP 2] Show key config fields"

grep -n "run_name\|decoder_type\|use_hybrid_gate\|enable_self_localization\|localization_gate_init_bias\|use_lora\|phase_attention_mode\|phase_bias_learnable\|batch_size\|num_workers\|eval_num_clips\|epochs\|warmup_epochs\|phase_ce_weight\|curve_edv_weight\|curve_esv_weight\|curve_smooth_weight\|branch_consistency_weight\|self_endpoint_weight\|lowef_risk_start_epoch\|lowef_risk_ramp_epochs" \
  configs/structure_ablation/${CURVE_RUN}.yaml \
  configs/structure_ablation/${ENDPOINT_RUN}.yaml \
  configs/structure_ablation/${CURVE_RUN}_eval_bs${EVAL_BS}_w${EVAL_WORKERS}.yaml \
  configs/structure_ablation/${ENDPOINT_RUN}_eval_bs${EVAL_BS}_w${EVAL_WORKERS}.yaml


run_train() {
  local RUN="$1"
  local CFG="configs/structure_ablation/${RUN}.yaml"
  local LOG="logs/${RUN}.log"
  local CKPT="outputs/${RUN}/checkpoints/best_mae.pt"

  echo
  echo "============================================================"
  echo "[TRAIN] ${RUN}"
  echo "[TRAIN] config=${CFG}"
  echo "[TRAIN] log=${LOG}"
  echo "============================================================"

  if [[ -f "${CKPT}" && "${FORCE_TRAIN}" != "1" ]]; then
    echo "[SKIP TRAIN] Found existing checkpoint: ${CKPT}"
    echo "[SKIP TRAIN] Set FORCE_TRAIN=1 to retrain."
  else
    python -m src.train.train_stage2_measurement \
      --config "${CFG}" 2>&1 | tee "${LOG}"
  fi

  if [[ ! -f "${CKPT}" ]]; then
    echo "[ERROR] Missing checkpoint after training: ${CKPT}"
    exit 1
  fi

  echo "[OK] checkpoint=${CKPT}"
}


run_eval() {
  local RUN="$1"
  local CFG="configs/structure_ablation/${RUN}_eval_bs${EVAL_BS}_w${EVAL_WORKERS}.yaml"
  local CKPT="outputs/${RUN}/checkpoints/best_mae.pt"
  local OUT="outputs/${RUN}/checkpoints/eval_test_${EVAL_CLIPS}clips_best_mae_bs${EVAL_BS}_w${EVAL_WORKERS}"
  local LOG="logs/${RUN}_eval_test_${EVAL_CLIPS}clips_bs${EVAL_BS}_w${EVAL_WORKERS}.log"
  local METRICS="${OUT}/metrics.json"

  echo
  echo "============================================================"
  echo "[EVAL] ${RUN}"
  echo "[EVAL] config=${CFG}"
  echo "[EVAL] checkpoint=${CKPT}"
  echo "[EVAL] output=${OUT}"
  echo "[EVAL] log=${LOG}"
  echo "============================================================"

  if [[ -f "${METRICS}" && "${FORCE_EVAL}" != "1" ]]; then
    echo "[SKIP EVAL] Found existing metrics: ${METRICS}"
    echo "[SKIP EVAL] Set FORCE_EVAL=1 to re-evaluate."
  else
    python -m src.eval.evaluate_stage2 \
      --config "${CFG}" \
      --checkpoint "${CKPT}" \
      --split TEST \
      --eval_num_clips "${EVAL_CLIPS}" \
      --output_dir "${OUT}" 2>&1 | tee "${LOG}"
  fi

  if [[ ! -f "${METRICS}" ]]; then
    echo "[ERROR] Missing metrics after evaluation: ${METRICS}"
    exit 1
  fi

  echo "[OK] metrics=${METRICS}"
  cat "${METRICS}"
}


echo
echo "[STEP 3] Run curve-only training and evaluation"
run_train "${CURVE_RUN}"
run_eval "${CURVE_RUN}"


echo
echo "[STEP 4] Run endpoint-only training and evaluation"
run_train "${ENDPOINT_RUN}"
run_eval "${ENDPOINT_RUN}"


echo
echo "[STEP 5] Collect summary CSV"

python - <<PY
import json
import csv
from pathlib import Path

runs = [
    "stage2_struct_ablation_curve_only_300",
    "stage2_struct_ablation_endpoint_only_300",
]

eval_bs = "${EVAL_BS}"
eval_workers = "${EVAL_WORKERS}"
eval_clips = "${EVAL_CLIPS}"

rows = []
for run in runs:
    metrics_path = Path(
        f"outputs/{run}/checkpoints/eval_test_{eval_clips}clips_best_mae_bs{eval_bs}_w{eval_workers}/metrics.json"
    )
    if not metrics_path.exists():
        print("[WARN] missing", metrics_path)
        continue

    m = json.load(open(metrics_path))
    row = {
        "run": run,
        "MAE_EDV": m.get("MAE_EDV"),
        "MAE_ESV": m.get("MAE_ESV"),
        "MAE_SV": m.get("MAE_SV"),
        "MAE_EF": m.get("MAE_EF"),
        "EF_lt_40_MAE": m.get("EF_lt_40_MAE"),
        "EF_40_50_MAE": m.get("EF_40_50_MAE"),
        "EF_ge_50_MAE": m.get("EF_ge_50_MAE"),
        "HFrEF_miss_rate": m.get("HFrEF_miss_rate"),
        "borderline_to_normal_rate": m.get("borderline_to_normal_rate"),
        "EF_bucket_accuracy": m.get("EF_bucket_accuracy"),
        "EF_interval_coverage": m.get("EF_interval_coverage"),
        "mean_EF_interval_width": m.get("mean_EF_interval_width"),
    }
    rows.append(row)

out = Path("outputs/structure_ablation_300_curve_endpoint_summary.csv")
out.parent.mkdir(parents=True, exist_ok=True)

fields = [
    "run",
    "MAE_EDV",
    "MAE_ESV",
    "MAE_SV",
    "MAE_EF",
    "EF_lt_40_MAE",
    "EF_40_50_MAE",
    "EF_ge_50_MAE",
    "HFrEF_miss_rate",
    "borderline_to_normal_rate",
    "EF_bucket_accuracy",
    "EF_interval_coverage",
    "mean_EF_interval_width",
]

with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("[SUMMARY] saved:", out)
for r in rows:
    print(r)
PY

echo
echo "============================================================"
echo "[DONE] Curve-only and endpoint-only 300-epoch training/eval finished."
echo "============================================================"
