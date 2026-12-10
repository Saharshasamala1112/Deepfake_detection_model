# Phase 3K — Evaluation Protocol

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/evaluation/protocol.py`

## 1. Purpose

Define a reproducible protocol for every research evaluation: what was evaluated, on which data, with which model and checkpoint, under which preprocessing, split, metric definitions, threshold policy, calibration method and uncertainty method. A recorded protocol makes an evaluation reproducible; it does not make the model trained, validated or accurate.

## 2. Protocol Record

`EvaluationProtocol` (schema `indicdeepguard_evaluation_protocol_v1`, version `1.0`) records:

| Field | Requirement |
|---|---|
| `experiment_id` | Non-empty |
| `dataset_id`, `dataset_variant`, `dataset_version` | Non-empty |
| `integrity_manifest_sha256` | 64 lowercase hex |
| `model_id`, `model_version` | Non-empty |
| `checkpoint_sha256` | 64 lowercase hex |
| `preprocessing_config_hash` | 64 lowercase hex |
| `evaluation_split` | `train`, `val`, `calibration` or `test` |
| `label_mapping` | Exactly `{"real": 0, "fake": 1}` |
| `random_seeds` | Non-empty non-negative integers |
| `evaluation_timestamp` | Non-empty ISO-8601 string |
| `metric_definitions_version` | e.g. `indicdeepguard_metrics_v1` |
| `threshold_policy` | `fixed_0.5`, `validation_optimized` or `predeclared` |
| `calibration_method` | `none` or `temperature_scaling` |
| `uncertainty_method` | `none`, `selective_prediction` or `group_bootstrap` |
| `threshold_selection_split` | `none`, `validation` or `calibration` (never `test`) |
| `calibration_fit_split` | `none`, `validation` or `calibration` (never `test`) |
| `exclusions` | Tuple of documented non-empty reasons |

`fingerprint` is the SHA-256 of the canonical JSON serialization, so any configuration change changes the fingerprint. `from_mapping` round-trips a serialized protocol.

## 3. Leakage Prevention Rules

- **No training/validation data as held-out test data.** `assert_held_out_evaluation` rejects any final evaluation whose split is not `test`.
- **No test labels for selection.** Threshold selection and calibration fitting must happen on `validation` or `calibration` splits; `test` is rejected at protocol construction and at calibration artifact construction.
- **Exact label mapping.** A flipped `real`/`fake` mapping is rejected rather than silently accepted.
- **Explicit exclusions.** Excluded samples or reasons are recorded, never silently dropped.
- **Split isolation.** `check_split_isolation(splits, groups=...)` verifies that the test split shares no sample ID and no identity/source group with train/validation/calibration.

## 4. Split Isolation Contract

`check_split_isolation` reuses the repository's group-aware overlap detector. It returns:

- `status`: `PASS` or `BLOCKED`;
- findings: `duplicate_assignment`, `test_overlap`, `group_overlap`, `unknown_group_mapping`, `group_metadata_absent`;
- `group_check_status`: `CHECKED` or `UNAVAILABLE`.

Without group metadata the status is `BLOCKED`, because identity leakage cannot be excluded. Unknown group values are not treated as distinct identities.

## 5. Cross-Dataset Plans

`CrossDatasetPlan` records source datasets, target dataset, source checkpoint hash, approved datasets, checkpoint-selection data, test-time adaptation declaration and seed. `validate_cross_dataset_plan` fails closed unless:

- every source and the target are approved and `READY`;
- checkpoint selection used source data only;
- any test-time adaptation has a separate protocol document;
- identity, source-video and file-hash token sets are supplied and show no source/target overlap.

A target dataset may not also be a source. No cross-dataset result can exist in this checkout (no authorized data, no trained model).

## 6. Robustness Transform Registry

`ROBUSTNESS_TRANSFORMS` documents each transformation with name, kind (`pixel`, `temporal`, `multimodal`), fixed parameters, parameter range, whether it preserves the semantic label, description and limitation. Pixel transforms (`jpeg_compression`, `resolution_scale`, `brightness_shift`, `contrast_scale`, `gaussian_blur`, `gaussian_noise`, `center_crop`) are deterministic and seeded. Temporal (`frame_rate_resample`) and multimodal (`av_desynchronization`) transforms are documented but not applied at frame level because the full pipeline is required.

## 7. Group-Aware Bootstrap

`group_bootstrap_ci` resamples **groups** (identity, speaker or source video), never individual frames, and reports percentile CIs with defined/undefined resample counts. `paired_group_bootstrap_difference` compares two models on identical resampled groups. Neither performs a significance test; a percentile interval is not a p-value.

## 8. Report Structure

`EvaluationReport` (schema `indicdeepguard_evaluation_report_v1`) requires every section to declare a status from:

`COMPLETED`, `BLOCKED`, `NOT_RUN`, `UNAVAILABLE`, `UNDEFINED`.

A missing result is never represented as zero, and generating a report is never evidence that a test passed.

## 9. Limitations

- The protocol records intent; software cannot verify that a threshold was truly optimized off-test.
- Bootstrap intervals depend on exchangeability assumptions.
- Split isolation depends on declared opaque tokens being correct.
- No real dataset, trained model or authorized evaluation exists in this checkout.
