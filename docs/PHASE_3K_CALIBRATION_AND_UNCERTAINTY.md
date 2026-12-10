# Phase 3K — Calibration and Uncertainty

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/evaluation/calibration.py`

## 1. Purpose

Define the calibration and uncertainty methodology: fitting a calibration map on approved data, measuring calibration, and performing selective prediction. Calibration is a methodology, not evidence of detection quality, and it can never make an untrained or unvalidated model research eligible.

## 2. Score Semantics

- Raw sigmoid outputs are **uncalibrated scores**, never "confidence" or probabilities of authenticity.
- Temperature scaling produces **fitted probabilities** on the declared split; they remain conditional on the model and data used.
- No value is named `confidence` in new research contracts.

## 3. Temperature Scaling

`sigmoid(logit / T)` with one positive temperature `T`.

Fitting (`fit_temperature`):
- deterministic coarse-to-fine grid search minimizing mean binary NLL (601 log-spaced candidates from `e^-3` to `e^3`, then four refinement rounds);
- requires `split_role` in `calibration` or `validation`; `test` is rejected before computation;
- requires the model checkpoint SHA-256 and a model ID;
- records pre/post Brier, NLL and ECE;
- perfectly separable data can drive `T` to an extreme value; this is a property of the data, not a validated calibration.

## 4. Calibration Artifact

`CalibrationArtifact` (schema `indicdeepguard_calibration_artifact_v1`, version `1.0`) is immutable and carries: temperature, fitted split, sample/positive counts, model ID, checkpoint SHA-256, pre/post summaries and claim boundary.

`from_dict` rejects:
- wrong schema or version;
- missing required fields;
- non-positive or non-finite temperature;
- a fit split other than `calibration`/`validation` (including `test`);
- a missing or malformed checkpoint hash.

`apply_calibration` accepts only a validated artifact.

## 5. Calibration Metrics

| Metric | Definition |
|---|---|
| Brier score | Mean squared difference between probability and outcome |
| Negative log-likelihood | Mean binary cross-entropy with explicit `1e-12` clipping |
| Reliability bins | Equal-width bins with count, mean score and observed positive rate |
| ECE | Sample-weighted mean gap between bin score and positive rate |
| MCE | Maximum bin gap |

**ECE/MCE limitations:** they depend on binning (fixed at equal-width here) and on the dataset; a low ECE does not prove calibration and can hide region-specific miscalibration. They are summaries, not guarantees.

## 6. Selective Prediction and Abstention

- `coverage_risk_curve`: confidence is `max(p, 1−p)`; for each unique confidence threshold, reports accepted count, coverage, error count and risk.
- `selective_prediction_summary(threshold)`: accepted/abstained counts, coverage, risk at one explicit threshold.
- No threshold is chosen automatically; there is no learned abstention policy.
- Coverage-versus-risk is reported, not optimized.

## 7. Split Isolation

Calibration parameters are fitted only on `calibration` or `validation` data. The held-out test split is never used for fitting, threshold selection or checkpoint selection. The protocol (`EvaluationProtocol`) additionally records `calibration_fit_split` and rejects `test`.

## 8. What Calibration Cannot Do

- Make an untrained model trained or a local checkpoint validated.
- Establish accuracy or generalization.
- Turn a synthetic fixture into research data.
- Provide forensic certainty.

## 9. Limitations

- One-parameter temperature scaling cannot correct all miscalibration shapes.
- ECE is binning-sensitive.
- No real calibration data or validated model exists in this checkout.
