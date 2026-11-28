# Graph schema

First-stage backend is JSON export; Neo4j is optional later.

## Nodes

- `Case`: case_id, split, source_dataset.
- `Video`: video_path, frame_count, fps, view.
- `Prediction`: pred_edv, pred_esv, pred_sv, pred_ef, aux_pred_ef, bucket probabilities.
- `Uncertainty`: sigma_ef, ef_interval_low, ef_interval_high, interval crossings, gp_difficulty, u_ed, u_es.
- `QualityIssue`: quality_score, quality_level, degradation_type, severity.
- `MotionPattern`: area_proxy_t, tracking_confidence, motion_smoothness, motion_asymmetry.
- `SegmentationReliability`: dice_ed, dice_es, phase_entropy.
- `FailureMode`: failure_type, abs_err_ef, abs_err_esv, overconfidence flags.
- `RiskDecision`: risk_decision, defer_reason, explanation.

## Relationships

- `Case HAS_VIDEO Video`
- `Case HAS_PREDICTION Prediction`
- `Prediction HAS_UNCERTAINTY Uncertainty`
- `Video HAS_QUALITY QualityIssue`
- `Video HAS_MOTION_PATTERN MotionPattern`
- `Prediction HAS_FAILURE FailureMode`
- `Case ASSIGNED_TO RiskDecision`
- `Case SIMILAR_TO HistoricalCase`

## Graph-RAG retrieval keys

EF bucket, EF interval width, GP difficulty, quality score, phase entropy, segmentation reliability, and motion pattern fields are used to retrieve similar historical cases and estimate similar-case miss/error risk.
