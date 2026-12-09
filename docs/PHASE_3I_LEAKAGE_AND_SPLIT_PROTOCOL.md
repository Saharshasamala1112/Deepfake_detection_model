# Phase 3I — Leakage and Split Protocol

**Status:** IMPLEMENTED AND TESTED (software protocol only)  
**Date:** 2026-12-09  
**Module:** `data_engineering/temporal_leakage.py`

## 1. Purpose

Ensure that temporal annotation records derived from the same source video, identity, file or recording session cannot leak across train/validation/test splits, and that a split is never constructed from absent grouping evidence.

## 2. Reused Infrastructure

The protocol reuses the Phase 2 group-aware split utilities:

- `data_engineering.splitting.detect_split_overlaps` — post-assignment overlap detection by field.
- `data_engineering.splitting.find_duplicate_hashes` — duplicate file-hash groups.
- The established group policies (`identity`, `speaker`, `source_video`, `split_group`, `none`).

Phase 3I adds an annotation-specific policy set (`identity`, `source_video`, `dataset_origin`, `none`) and annotation-level checks without changing the existing split behavior.

## 3. Record Inputs

Each annotation contributes:

| Token | Source field | Missing handling |
|---|---|---|
| Annotation ID | `annotation_id` | Structural error |
| Source video | `source_video_id` | Structural error |
| File checksum | `source_file_sha256` | Treated as unknown, never fabricated |
| Identity | `identity_id` | Reported as **unknown**, not as a distinct identity |
| Dataset origin | `dataset_origin` | Not checked when absent |

## 4. Checks

1. **Source-video overlap across splits** (`source_video_across_splits`) — error.
2. **Identity overlap across splits** (`identity_across_splits`) — error.
3. **Duplicate file hash across splits** (`duplicate_hash_across_splits`) — error.
4. **Duplicate hash group** (`duplicate_hash_group`) — warning: the records are one indivisible unit even inside one split.
5. **Unknown identity group** (`unknown_identity_group`) — error under the identity policy unless the caller explicitly sets `allow_unknown_groups=True` (then warning). The readiness gate still blocks unresolved identity mappings.
6. **Annotation assigned to multiple splits** (`annotation_in_multiple_splits`) — error.
7. **Dataset-origin conflict** (`dataset_origin_conflict`) — error when one source video is declared under multiple dataset origins.
8. **Cross-dataset provenance conflict** (`cross_dataset_provenance_conflict`) — error when one file checksum is declared under multiple dataset origins.
9. **Unassigned annotations** — reported; `split_ready` becomes `False`.
10. **Unknown annotation IDs in a split** — structural `LeakageError`.

## 5. Status Semantics

| Status | Meaning |
|---|---|
| `CLEAN` | No error-severity finding |
| `BLOCKED` | At least one error-severity finding |

`split_ready` is `True` only when a split was supplied, no error findings exist and every annotation is assigned exactly once. `CLEAN` does not imply `split_ready` and neither implies research authorization.

## 6. Unknown Is Not Distinct

An annotation without an identity token is counted in `unknown_identity_annotation_ids`. It is never assigned a synthetic identity and never assumed to be unique. Under the identity policy this blocks split readiness unless the caller explicitly accepts the weaker policy, and always blocks readiness stage G.

## 7. Group-Aware Split Validation

`detect_annotation_leakage(annotations, splits=..., group_policy=...)` validates:

- every split name is a non-empty string;
- every referenced ID exists;
- no ID is assigned twice;
- no identity/source/hash appears in more than one split;
- no dataset-origin conflict exists.

A split is not constructed here. The function audits a caller-supplied assignment; the existing `split_manifest` remains the only split constructor, and it independently rejects leakage after assignment.

## 8. Ground-Truth to Phase 3H.3 Mapping and Future Metrics

`map_intervals_to_sampled_frames` maps validated ground-truth intervals onto an explicit sampled frame list (frame bounds first, then timestamps; unannotated frames stay `None`; conflicts are explicit; unmappable intervals are reported). Ground truth and `SuspiciousTemporalSegment` predictions remain distinct types.

Future evaluation metrics (documented, **not computed** in this phase):

| Metric | Definition |
|---|---|
| Temporal IoU | Intersection over union of predicted and ground-truth interval unions |
| Segment precision / recall | Matched segments at an IoU threshold over predicted / ground-truth counts |
| Frame-level precision / recall | Per sampled frame using mapped labels |
| Boundary localization error | Absolute start/end timestamp differences for matched segments |
| False-positive duration | Predicted suspicious time outside ground truth |
| False-negative duration | Ground-truth suspicious time not predicted |
| Per-category metrics | Only where the dataset supplies a category vocabulary |

These require authorized ground truth and real model predictions. No number is computed here.

## 9. Limitations

- Group tokens are only as reliable as the dataset's metadata.
- Unknown identity blocks rather than being resolved.
- No split is created or modified by Phase 3I.
- Synthetic fixtures exercise the software only.
