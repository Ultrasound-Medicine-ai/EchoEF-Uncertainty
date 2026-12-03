# Reproducibility of the TIM experiments

This note documents the Stage-2 loss terms, Gaussian process settings, reliability features, EF uncertainty scale fitting, and clip sampling.

## Stage-2 loss terms and weights

Equation (30) groups the terms by function. Weights are applied to the individual penalties as listed below. See `src/losses/stage2_losses.py` and `src/train/train_stage2_measurement.py`.

| Group | Components and weights |
| --- | --- |
| Volume regression | Smooth L1 for fused EDV (1.2 to 1.0), ESV (1.6 to 1.5), and SV (1.0). |
| EF regression | Smooth L1 for EF derived from fused volumes (0.6 to 1.0). |
| Auxiliary supervision | Smooth L1 for auxiliary EF (0.2), EF category cross-entropy (0.5), heteroscedastic Gaussian negative log-likelihood for EF (0.02), and the late asymmetric EF penalty (up to 0.08). |
| Phase supervision | Sum of ED and ES cross-entropy for samples with valid tracings (0.2). The phase and EF category cross-entropy terms use label smoothing of 0.03. |
| Curve supervision | Smooth L1 for curve EDV and ESV (0.15 each) and curve smoothness (0.02). The smoothness penalty is the mean absolute first difference plus half the mean absolute second difference. |
| Endpoint supervision | Endpoint regression (0.25) and localization gate supervision (0.05). The endpoint penalty is half the sum of EDV and ESV smooth L1 plus one quarter of endpoint EF smooth L1. The gate penalty is smooth L1 between the mean of the EDV and ESV gate outputs and detached phase confidence. |
| Physiological constraints | Volume ordering (0.1), relative volume error (0.1), log-volume error (0.25), ESV-to-EDV ratio error (0.4 to 0.8), training-tracing area-ratio supervision (0.05), and an EF range penalty (0.02). |
| Interbranch consistency | Mean absolute difference between pooled-branch and curve-branch EF (0.02). |

The main weight schedule holds the initial values through epoch 40 and interpolates linearly to the final values by epoch 70. The effective asymmetric EF weight is zero through epoch 200 and rises linearly to 0.08 by epoch 250. The asymmetric loss penalizes predictions above 39% for reference EF below 40% and applies a half-weighted penalty to predictions below 48% for reference EF at least 50%.

The volume-order penalty is the positive part of predicted ESV minus predicted EDV plus 1 mL. Relative volume errors divide absolute errors by the reference volumes with a 1 mL floor. The log-volume term uses smooth L1 on log-one-plus volumes. Log-volume and ratio calculations clip EDV to 10–500 mL and ESV to 5–400 mL. The ratio term uses smooth L1 on ESV-to-EDV ratios clipped to 0–2, with twice the weight for reference EF below 40%. The area-ratio term compares the predicted volume ratio with the traced ES-to-ED area ratio using smooth L1 for valid training tracings. The EF range term penalizes values below 0% or above 100%.

## Gaussian process settings and GP-assisted features

The smoother is applied separately to the predicted volume-evidence curve and the predicted ED and ES weight sequences. It uses 64 equally spaced points on normalized time [0, 1], per-sequence standardization, a radial basis function kernel with unit signal variance, a length scale of 0.16, and a white-noise standard deviation of 0.08. Diagonal jitter is 0.000001. The GP descriptors are used for estimating the EF interval scale. See `src/uq/gp_multisource_conformal.py`.

The GP-assisted scale model uses 44 features:

- All ten suffixes `resid_mean`, `resid_max`, `post_std_mean`, `post_std_max`, `ed_unc`, `es_unc`, `jitter_l1`, `jitter_l2`, `hf_ratio`, and `range` are used for each of `gp_volume_`, `gp_edprob_`, and `gp_esprob_`. Endpoint summaries average posterior standard deviations within two positions of each predicted endpoint.
- `gp_dynamic_uncertainty` is the mean of the positive, robust-standardized values of the 27 GP descriptors obtained by omitting the three `range` values. For the common-split comparison, centering and scaling for this summary use the scale-fitting subset's medians and interquartile ranges.
- The other 13 columns are `u_phase`, `u_mask`, `u_geometry`, `u_branch`, `u_self_curve`, `u_clip`, `u_spatial`, `u_curve_smoothness`, `u_area_ratio_err_proxy`, `u_large_volume`, `u_threshold_40`, `u_threshold_50`, and `u_gp`. The area-ratio inconsistency proxy compares predicted ESV-to-EDV ratios across branches. The mask and geometry terms follow the missing-column fallbacks in `add_multisource_features`.

## Nested scale-model features

The nested model uses the following 48 columns in the saved fitting order. See `scripts/run_nested_conformal_check.py`.

```text
pred_edv
pred_esv
pred_sv
pred_ef
aux_pred_ef
pooled_edv
pooled_esv
pooled_ef
curve_edv
curve_esv
curve_ef
hybrid_alpha
hybrid_gate_edv
hybrid_gate_esv
branch_disagreement
phase_attention_entropy
phase_beta
prob_low
prob_mid
prob_preserved
pred_ed_index
pred_es_index
sigma_ef
clip_ef_std
clip_edv_std
clip_esv_std
ed_weight_entropy
es_weight_entropy
phase_confidence
uncertainty_difficulty
self_curve_disagreement
localization_gate_edv
localization_gate_esv
spatial_entropy
phase_selection_temperature
volume_curve_range
volume_curve_smoothness
frame_count
fps
dist_to_40
dist_to_50
min_dist_to_threshold
pred_volume_sum
pred_volume_gap
pred_esv_edv_ratio
abs_pooled_curve_ef_diff
abs_final_pooled_ef_diff
abs_final_curve_ef_diff
```

## EF scale fitting

Both scale models fit transformed absolute residuals between the video-level EF estimate and reference EF, with residuals expressed in percentage points. Ridge regression uses a penalty coefficient of 1 and an unpenalized intercept.

- **GP-assisted scale.** Clip the absolute residual to [0.5, 30] and then take its natural logarithm. Standardize the features with means and standard deviations from the fitting subset. Exponentiate the fitted log-scale and clip the result to [0.5, 30].
- **Nested scale.** Apply a residual floor of 0.000001, add 0.1, and then take the natural logarithm. Impute missing or nonfinite features with fitting-subset medians and standardize using those medians and the corresponding standard deviations. Exponentiate the fitted log-scale and clip the result to [0.5, 80].

In the common-split comparison, the 1,288 validation videos were split with seed 2026 into two disjoint subsets of 644 videos for scale fitting and conformal quantile estimation. For the latter, the scores are the absolute EF residuals divided by their predicted scales. The resulting quantile multiplied by the scale of a test video gives its interval half-width around the EF point estimate.

## Clip sampling

Each clip contains 64 frames resized to 112 by 112 pixels and normalized with Kinetics statistics. See `src/data/echonet_dataset_stage.py`.

- **Training.** Draw a cycle-aware, random-window, or whole-video uniform clip with probabilities of 0.50, 0.30, and 0.20, respectively. The cycle-aware window spans the reference ED and ES frames with margins of 15% and 35% of the video length before and after the endpoints, truncated to valid frame indices. The random-window span is drawn uniformly from 45% to 85% of the video length, subject to a minimum of 64 frames when available. Its start is selected uniformly among valid starts. Frames are sampled uniformly within the selected window and rounded to integer indices. Reference ED and ES indices guide sampling by replacement of the nearest sampled indices.
- **Validation and test.** Deterministic multiclips start with a whole-video uniform clip and a cycle-aware clip. The remaining windows have centers spaced evenly over 25%–75% of the video duration and a target span of 65% of its frame count, subject to the 64-frame minimum when available. Reference ED and ES indices guide frame selection. Checkpoint selection uses five clips per validation video. Table II uses ten clips per video, averaging EDV and ESV separately before computing SV and EF.
