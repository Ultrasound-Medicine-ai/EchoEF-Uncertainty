# EchoEF-Uncertainty

Research code for *Structured Echocardiographic Video Measurement with Prediction-Derived Uncertainty for Ejection Fraction Assessment*.

The framework estimates left ventricular end-diastolic volume (EDV) and end-systolic volume (ESV) from apical four-chamber echocardiographic videos, derives stroke volume and ejection fraction (EF) from those estimates, and constructs case-specific EF prediction intervals.

## Reproducibility

[Experiment settings](TIM_REPRODUCIBILITY.md) documents the individual loss terms and weight schedules in (30), the Gaussian process settings, the complete reliability feature lists, the scale-fitting targets for (34), and the training and evaluation clip sampling rules.

Obtain [EchoNet-Dynamic](https://echonet.github.io/dynamic/) under its data-use terms. Set the `filelist_csv`, `volume_tracings_csv`, and `video_dir` fields in the saved experiment configuration to the dataset paths on your system. Run the commands below from the project root in the experiment environment. Video inference uses Python 3.10, PyTorch and its matching torchvision build, OpenCV, NumPy, pandas, PyYAML, tqdm, and the dataset loader source under `src/data/`. The bootstrap analysis needs only Python, NumPy, pandas, and the two test prediction files.

## Stage-2 point estimates

Use the configuration and checkpoint saved for the relevant run. Table II uses ten clips per video. The command below writes one prediction row per video and summary metrics.

```bash
RUN=stage2_tim_v2_one_shot_tracing_fixed

python -m src.eval.evaluate_stage2 \
  --config "outputs/$RUN/config.yaml" \
  --checkpoint "outputs/$RUN/checkpoints/best_mae.pt" \
  --split TEST \
  --eval_num_clips 10 \
  --output_dir "outputs/$RUN/checkpoints/eval_test_10clips_best_mae"
```

Use the corresponding saved evaluation configuration and checkpoint to evaluate a structural ablation, and retain the variant's own prediction file.

## Structural ablation confidence interval

Use the full-fusion and pooled-only test prediction files corresponding to Table III. The script checks the 1,276 test case identifiers, reference EF values, and published rounded MAEs. It resamples paired cases with replacement 10,000 times using seed 3407 and reports the percentile 95% confidence interval for full-fusion MAE minus pooled-only MAE, in EF percentage points.

```bash
python scripts/paired_ablation_bootstrap.py \
  --full-fusion path/to/full_fusion/predictions.csv \
  --pooled-only path/to/pooled_only/predictions.csv \
  --output outputs/ablation_bootstrap.json
```

The interval quantifies test-cohort sampling uncertainty for the trained checkpoints.

## EF interval calibration

For the nested scale model, use the saved validation and test predictions. Use the 10-clip export for each split and the same point-estimation checkpoint.

```bash
python scripts/run_nested_conformal_check.py \
  --val_csv path/to/validation/predictions.csv \
  --test_csv path/to/test/predictions.csv \
  --out_dir outputs/nested_calibration \
  --seed 2026 --fit_frac 0.5 --alphas 0.05 0.10
```

The GP-assisted feature and scale functions are implemented in `src/uq/gp_multisource_conformal.py`. See the [experiment settings](TIM_REPRODUCIBILITY.md) for the configuration of each scale model.
