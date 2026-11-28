#!/usr/bin/env bash
set -euo pipefail

cd /mnt/tim

# ============================================================
# Global settings
# ============================================================
FULL_RUN="${FULL_RUN:-stage2_ablation_no_lora_no_phase_bias}"
FULL_CONFIG="${FULL_CONFIG:-configs/lora_phase_ablation/${FULL_RUN}.yaml}"
if [ ! -f "$FULL_CONFIG" ]; then
  FULL_CONFIG="outputs/${FULL_RUN}/config.yaml"
fi
FULL_CKPT="${FULL_CKPT:-outputs/${FULL_RUN}/checkpoints/best_mae.pt}"

BASE_CONFIG="${BASE_CONFIG:-$FULL_CONFIG}"

CONFIG_DIR="configs/structure_ablation"
LOG_DIR="logs/tim_all_remaining_experiments"
OUT_DIR="outputs/tim_all_remaining_experiments"

ABLATION_BATCH_SIZE="${ABLATION_BATCH_SIZE:-8}"
ABLATION_EPOCHS="${ABLATION_EPOCHS:-300}"
TRAIN_EVAL_CLIPS="${TRAIN_EVAL_CLIPS:-1}"

TEST_EVAL_CLIPS="${TEST_EVAL_CLIPS:-10}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
EVAL_NUM_WORKERS="${EVAL_NUM_WORKERS:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"

DO_STRUCT_ABLATION="${DO_STRUCT_ABLATION:-1}"
DO_FINAL_EVAL="${DO_FINAL_EVAL:-1}"
DO_NESTED_UQ="${DO_NESTED_UQ:-1}"
DO_TRIAGE="${DO_TRIAGE:-1}"
DO_MIMIC_AUDIT="${DO_MIMIC_AUDIT:-1}"
DO_COMPLEXITY="${DO_COMPLEXITY:-1}"

MIMIC_AUDIT_CSV="${MIMIC_AUDIT_CSV:-}"

mkdir -p "$CONFIG_DIR" "$LOG_DIR" "$OUT_DIR"

echo "[INFO] FULL_RUN=$FULL_RUN"
echo "[INFO] FULL_CONFIG=$FULL_CONFIG"
echo "[INFO] FULL_CKPT=$FULL_CKPT"
echo "[INFO] BASE_CONFIG=$BASE_CONFIG"
echo "[INFO] OUT_DIR=$OUT_DIR"

if [ ! -f "$BASE_CONFIG" ]; then
  echo "[ERROR] BASE_CONFIG not found: $BASE_CONFIG"
  exit 1
fi

# ============================================================
# Utility functions
# ============================================================
run_train_if_needed() {
  local run="$1"
  local cfg="$2"
  local log="$LOG_DIR/${run}_train.log"

  if [ -f "outputs/${run}/checkpoints/best_mae.pt" ]; then
    echo "[SKIP TRAIN] ${run}: best_mae.pt exists."
    return 0
  fi

  echo ""
  echo "============================================================"
  echo "[TRAIN] $run"
  echo "[CONFIG] $cfg"
  echo "============================================================"

  python -m src.train.train_stage2_measurement \
    --config "$cfg" \
    2>&1 | tee "$log"
}

run_eval_if_needed() {
  local run="$1"
  local cfg="$2"
  local ckpt="$3"
  local split="$4"
  local out_suffix="$5"
  local out_path="outputs/${run}/checkpoints/${out_suffix}"
  local log="$LOG_DIR/${run}_${split}_${out_suffix}.log"

  if [ -f "${out_path}/metrics.json" ] && [ -f "${out_path}/predictions.csv" ]; then
    echo "[SKIP EVAL] ${run} ${split}: ${out_path}/metrics.json exists."
    return 0
  fi

  if [ ! -f "$ckpt" ]; then
    echo "[ERROR] checkpoint not found: $ckpt"
    exit 1
  fi

  echo ""
  echo "============================================================"
  echo "[EVAL] $run split=$split"
  echo "[CONFIG] $cfg"
  echo "[CKPT] $ckpt"
  echo "[OUT] $out_path"
  echo "============================================================"

  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m src.eval.evaluate_stage2 \
    --config "$cfg" \
    --checkpoint "$ckpt" \
    --split "$split" \
    --eval_num_clips "$TEST_EVAL_CLIPS" \
    --output_dir "$out_path" \
    2>&1 | tee "$log"
}

# ============================================================
# 1. Generate structural ablation configs
# ============================================================
python scripts/tim_all_experiments_helpers.py make_struct_configs \
  --base_config "$BASE_CONFIG" \
  --config_dir "$CONFIG_DIR" \
  --epochs "$ABLATION_EPOCHS" \
  --batch_size "$ABLATION_BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --train_eval_clips "$TRAIN_EVAL_CLIPS" \
  --test_eval_clips "$TEST_EVAL_CLIPS" \
  --eval_batch_size "$EVAL_BATCH_SIZE" \
  --eval_num_workers "$EVAL_NUM_WORKERS"

POOLED_RUN="stage2_struct_ablation_pooled_only_300ep"
CURVE_RUN="stage2_struct_ablation_curve_only_300ep"
NO_ENDPOINT_RUN="stage2_struct_ablation_full_no_endpoint_300ep"

EVAL_SUFFIX="eval_test_${TEST_EVAL_CLIPS}clips_best_mae_bs${EVAL_BATCH_SIZE}_w${EVAL_NUM_WORKERS}"
VAL_SUFFIX="eval_val_${TEST_EVAL_CLIPS}clips_best_mae_bs${EVAL_BATCH_SIZE}_w${EVAL_NUM_WORKERS}"

# ============================================================
# 2. Structural ablation: pooled -> curve -> no endpoint
# ============================================================
if [ "$DO_STRUCT_ABLATION" = "1" ]; then
  for RUN in "$POOLED_RUN" "$CURVE_RUN" "$NO_ENDPOINT_RUN"; do
    CFG="${CONFIG_DIR}/${RUN}.yaml"
    EVAL_CFG="${CONFIG_DIR}/${RUN}_eval_bs${EVAL_BATCH_SIZE}_w${EVAL_NUM_WORKERS}.yaml"
    CKPT="outputs/${RUN}/checkpoints/best_mae.pt"

    run_train_if_needed "$RUN" "$CFG"
    run_eval_if_needed "$RUN" "$EVAL_CFG" "$CKPT" "TEST" "$EVAL_SUFFIX"
  done
else
  echo "[SKIP] structural ablation disabled."
fi

# ============================================================
# 3. Final model VAL/TEST evaluation
# ============================================================
FINAL_EVAL_CFG="${CONFIG_DIR}/${FULL_RUN}_eval_bs${EVAL_BATCH_SIZE}_w${EVAL_NUM_WORKERS}.yaml"

python - <<PY
import yaml
from pathlib import Path

src = Path("${FULL_CONFIG}")
if not src.exists():
    src = Path("outputs/${FULL_RUN}/config.yaml")
dst = Path("${FINAL_EVAL_CFG}")

cfg = yaml.safe_load(open(src, "r"))
cfg["data"]["batch_size"] = int("${EVAL_BATCH_SIZE}")
cfg["train"]["batch_size"] = int("${EVAL_BATCH_SIZE}")
cfg["data"]["num_workers"] = int("${EVAL_NUM_WORKERS}")
cfg["data"]["eval_num_clips"] = int("${TEST_EVAL_CLIPS}")

dst.parent.mkdir(parents=True, exist_ok=True)
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False, allow_unicode=True)
print("[saved]", dst)
PY

if [ "$DO_FINAL_EVAL" = "1" ]; then
  run_eval_if_needed "$FULL_RUN" "$FINAL_EVAL_CFG" "$FULL_CKPT" "VAL" "$VAL_SUFFIX"
  run_eval_if_needed "$FULL_RUN" "$FINAL_EVAL_CFG" "$FULL_CKPT" "TEST" "$EVAL_SUFFIX"
else
  echo "[SKIP] final eval disabled."
fi

# ============================================================
# 4. Nested no-leak conformal calibration
# ============================================================
if [ "$DO_NESTED_UQ" = "1" ]; then
  VAL_CSV="outputs/${FULL_RUN}/checkpoints/${VAL_SUFFIX}/predictions.csv"
  TEST_CSV="outputs/${FULL_RUN}/checkpoints/${EVAL_SUFFIX}/predictions.csv"

  if [ -f "$VAL_CSV" ] && [ -f "$TEST_CSV" ]; then
    python scripts/tim_all_experiments_helpers.py nested \
      --val_csv "$VAL_CSV" \
      --test_csv "$TEST_CSV" \
      --output_dir "outputs/${FULL_RUN}/uq_nested" \
      --alpha 0.05 \
      --seed 2026 \
      --fit_ratio 0.5
  else
    echo "[WARN] Nested UQ skipped because VAL/TEST predictions are missing."
    echo "[WARN] VAL_CSV=$VAL_CSV"
    echo "[WARN] TEST_CSV=$TEST_CSV"
  fi
else
  echo "[SKIP] nested UQ disabled."
fi

# ============================================================
# 5. Clinical triage from nested conformal interval
# ============================================================
if [ "$DO_TRIAGE" = "1" ]; then
  INTERVAL_CSV="outputs/${FULL_RUN}/uq_nested/nested_conformal_alpha0.050.csv"

  if [ -f "$INTERVAL_CSV" ]; then
    python scripts/tim_all_experiments_helpers.py triage \
      --interval_csv "$INTERVAL_CSV" \
      --output_dir "outputs/${FULL_RUN}/clinical_triage_nested" \
      --thresholds 40 50
  else
    echo "[WARN] Triage skipped because interval csv is missing: $INTERVAL_CSV"
  fi
else
  echo "[SKIP] triage disabled."
fi

# ============================================================
# 6. MIMIC audit
# ============================================================
if [ "$DO_MIMIC_AUDIT" = "1" ]; then
  if [ -n "$MIMIC_AUDIT_CSV" ]; then
    python scripts/tim_all_experiments_helpers.py mimic_audit \
      --mimic_csv "$MIMIC_AUDIT_CSV" \
      --output_dir "outputs/${FULL_RUN}/mimic_audit_auto"
  else
    python scripts/tim_all_experiments_helpers.py mimic_audit \
      --output_dir "outputs/${FULL_RUN}/mimic_audit_auto"
  fi
else
  echo "[SKIP] MIMIC audit disabled."
fi

# ============================================================
# 7. Model complexity
# ============================================================
if [ "$DO_COMPLEXITY" = "1" ]; then
  python scripts/tim_all_experiments_helpers.py complexity \
    --run "$FULL_RUN" \
    --checkpoint "$FULL_CKPT" \
    --output_dir "outputs/${FULL_RUN}/complexity_auto" \
    --gpu "NVIDIA A30 24GB"
else
  echo "[SKIP] complexity disabled."
fi

# ============================================================
# 8. Collect everything into one file
# ============================================================
python scripts/tim_all_experiments_helpers.py collect \
  --output_dir "$OUT_DIR" \
  --full_run "$FULL_RUN" \
  --full_eval_suffix "$EVAL_SUFFIX" \
  --eval_suffix "$EVAL_SUFFIX"

echo ""
echo "============================================================"
echo "[DONE] All remaining TIM experiments pipeline completed."
echo "[OUTPUT DIR] $OUT_DIR"
echo "Main files:"
echo "  $OUT_DIR/all_experiment_results.xlsx"
echo "  $OUT_DIR/all_experiment_results.md"
echo "  $OUT_DIR/all_experiment_results.json"
echo "============================================================"
