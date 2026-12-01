# IndicDeepGuard Phase 3C — Visual Benchmarking Plan

**Date:** 2026-11-29  
**Status:** `PARTIALLY IMPLEMENTED` — reproducible comparison protocol and gated runner exist; no benchmark was executed.

This document specifies how a future fair comparison would be conducted. It reports **no** accuracy, AUC, calibration, speed or superiority result. Only the permitted status labels are used.

---

## 1. Models in scope

| Candidate | Catalog ID | Kind | Status | Boundary |
|---|---|---|---|---|
| EfficientNet-B0 control | `efficientnet_b0_v1` | classifier | `IMPLEMENTED AND TESTED` software; research `BLOCKED` | Existing one-logit Phase 0 model; preserved unchanged |
| Xception-style detector | `xception_v1` | classifier | `IMPLEMENTED AND TESTED` software; research `BLOCKED` | From scratch; no bundled or downloaded weights |
| FFT/DCT/high-frequency descriptors | `frequency_features_v1` | feature extractor | `IMPLEMENTED AND TESTED` software | Descriptors, not a trained detector |
| Spatial artifact descriptors | `spatial_artifact_features_v1` | feature extractor | `IMPLEMENTED AND TESTED` software | Descriptors, not localization or proof |

Vision Transformer remains `NOT IMPLEMENTED`. No descriptor-based classifier was trained; `descriptor_based_classifier` is `NOT IMPLEMENTED`.

## 2. Fair-comparison rules

Every classifier run must use:

- the same manifest and dataset identity/version;
- the same `split_id` with group-disjoint train/validation/test assignments;
- the same `seed`, preprocessing profile, batch size, optimizer, scheduler, learning rate, weight decay, epoch budget, imbalance policy and frozen threshold;
- validation-only checkpoint selection for each model;
- the same held-out test split, evaluated once after both models' checkpoints are frozen;
- an independent checkpoint and separate versioned experiment directory per model.

`build_experiment_model` constructs models only through the Phase 3B catalog. `VisualExperimentConfig` validates version identities, so an unapproved variant cannot silently enter a comparison. Results are `BLOCKED` before the dataset/approval gate passes.

No model is ranked by training loss. No claim of superiority is made without held-out metrics, controlled conditions and independent review.

## 3. Metrics to compute when valid data exists

Using the existing `core.evaluation` framework on caller-supplied labels and scores:

- accuracy, precision, recall, F1-score;
- ROC-AUC and PR-AUC;
- confusion matrix;
- Brier score and expected calibration error;
- threshold analysis computed on validation data only;
- per-manipulation and per-dataset breakdowns;
- opaque-ID false-positive and false-negative listings.

Validation metrics and held-out test metrics must be reported separately. If a class is absent, AUC values are reported as `None`, never fabricated.

## 4. Descriptor analysis

`frequency_descriptor_report` and `spatial_descriptor_report` compute, for caller-supplied tensors and labels:

- per-descriptor real/fake means and standard deviations;
- standardized mean differences;
- single-feature rank separation (ROC-AUC) with no assumed direction;
- extractor configuration summaries.

These are descriptive distribution checks. They do not emit predictions, prove manipulation, locate a manipulated region, or constitute a trained baseline. `score_delta_report` compares two caller-supplied score sets under a named perturbation and reports metric deltas; it does not generate the perturbation or claim robustness.

## 5. Robustness and generalization investigations

Permitted only with eligible, documented data and pre-registered protocols:

- compression sensitivity via separately controlled score sets;
- image resizing sensitivity via separately controlled score sets;
- false-positive/false-negative review by declared manipulation category;
- cross-manipulation generalization using disjoint manipulation groups;
- cross-dataset generalization only with independently sourced, separately authorised datasets and disjoint source-video groups.

Current status for all of these: `BLOCKED` / `NOT IMPLEMENTED`. No result exists.

## 6. Computational differences to record in a real run

For each model, a real experiment record should include parameter count, input resolution, training duration, checkpoint hash, device and epoch count. These are descriptive cost measurements, not evidence of accuracy. No timing benchmark was run here.

## 7. Experiment artifacts

Each new `experiments/visual/<experiment_id>/` directory contains configuration, gate report, split and dataset references, resolved training config, training outcome/history/summary, isolated checkpoint with metadata and SHA-256, validation and held-out evaluation reports, error analysis and a machine-readable result. No artifact from a prior experiment may be overwritten.

See `docs/PHASE_3C_EXPERIMENT_PROTOCOL.md` for the precise execution and leakage rules, and `docs/PHASE_3C_IMPLEMENTATION_REPORT.md` for verified status.
