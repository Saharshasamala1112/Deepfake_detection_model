# Phase 3K — Cross-Dataset Generalization

**Status:** IMPLEMENTED AND TESTED (software protocol only)  
**Date:** 2026-12-10  
**Module:** `core/evaluation/protocol.py`

## 1. Purpose

Define a source-to-target generalization protocol that cannot silently leak target information into model selection, and that is blocked whenever dataset approvals, readiness, annotations or model readiness are insufficient. No cross-dataset result exists in this checkout.

## 2. Supported Designs

- Train on dataset A, test on dataset B.
- Train on multiple approved source datasets, test on a separate target dataset.
- Leave-one-dataset-out evaluation (each dataset is the target once).
- Dataset-wise metric reporting and per-domain comparison.
- Cross-domain degradation: target metrics minus source metrics, reported per metric with confidence intervals from the group-aware bootstrap.

## 3. Plan Contract

`CrossDatasetPlan` records:

| Field | Requirement |
|---|---|
| `experiment_id` | Non-empty |
| `source_dataset_ids` | Non-empty, unique, no target |
| `target_dataset_id` | Not a source |
| `source_checkpoint_sha256` | 64 hex |
| `approved_dataset_ids` | Must contain every source and the target |
| `checkpoint_selection_data` | Must be `source_only` |
| `test_time_adaptation` | Boolean; requires a separate protocol document if true |
| `adaptation_protocol_document` | Explicit document reference |
| `random_seed` | Non-negative integer |

## 4. Validation Rules

`validate_cross_dataset_plan(plan, dataset_readiness=..., leakage_tokens=...)` returns `READY_FOR_PROTOCOL` only if:

1. Every dataset is approved and its readiness is exactly `READY`.
2. Checkpoint selection used source data only (never target labels).
3. Any test-time adaptation is declared with an explicit separate protocol.
4. Identity, source-video and file-hash token sets are supplied for both source and target, and none overlaps.

Missing leakage tokens produce a blocker; they are never assumed clean.

## 5. Leakage Enforcement

- **Identity:** the same person must not appear in source and target evaluation sets.
- **Source video:** the same original video (and its manipulated derivatives) must not cross datasets.
- **Duplicate media:** the same file hash must not cross datasets.
- Group-aware split construction remains the responsibility of `data_engineering.splitting` and the Phase 3I leakage auditor.

## 6. Metric Reporting

Every target report must list, per metric: value or `None`, defined/undefined status, sample count, group count, and a group-aware confidence interval when bootstrap is used. Per-domain tables must state which datasets were sources and which was the target, with the checkpoint hash and protocol fingerprint.

## 7. What Is Forbidden

- Selecting checkpoints with target test labels.
- Test-set adaptation unless it is a separately declared research protocol.
- Reporting a cross-dataset number from synthetic fixtures.
- Claiming generalization from one target dataset.
- Treating an unavailable metric as zero.

## 8. Current Status

**BLOCKED.** Phase 3J found no authorized local dataset. No cross-dataset plan can reach `READY_FOR_PROTOCOL` with real data, and no model is trained.

## 9. Limitations

- Token-based leakage checks depend on correct opaque metadata.
- Dataset readiness is a documentation state, not a legal permission.
- Bootstrap intervals are not significance tests.
