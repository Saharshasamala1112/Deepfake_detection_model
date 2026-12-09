# Phase 3I — Temporal Annotation Specification

**Status:** IMPLEMENTED AND TESTED (software specification only)  
**Date:** 2026-12-09  
**Module:** `data_engineering/temporal_annotations.py`

## 1. Purpose

Define the versioned, machine-readable temporal annotation schema used to describe video manipulation intervals for future authorized localization work. A schema-valid annotation is **not** a research-authorized annotation; authorization is assessed separately in `docs/PHASE_3I_DATA_GOVERNANCE_PROTOCOL.md`.

## 2. Schema Identity

- Schema name: `indicdeepguard_temporal_annotation_v1`
- Schema version: `1.0`
- Serialization: one JSON object per annotation document (not JSONL)
- No existing canonical schema was changed; this is an additive contract.

## 3. Document Structure

| Field | Required | Meaning |
|---|---|---|
| `schema` | yes | Must equal `indicdeepguard_temporal_annotation_v1` |
| `schema_version` | yes | Must equal `1.0` |
| `annotation_id` | yes | Opaque identifier, unique within a bundle |
| `dataset_id` | yes | Opaque dataset identifier |
| `source_video_id` | yes | Opaque source-video identifier |
| `source_file_sha256` | yes | 64 lowercase hex characters |
| `video_duration_seconds` | yes | Positive finite number |
| `timestamp_reference` | yes | Must be `original_video`; clip-relative input must be converted explicitly first |
| `annotation_source` | yes | Non-empty provenance string |
| `annotator_id` | yes | Opaque or approved pseudonymous identifier |
| `annotated_at` | yes | ISO-8601 timestamp |
| `granularity` | yes | `video`, `segment` or `frame` |
| `interval_convention` | yes | `inclusive` or `half_open` |
| `review_status` | yes | One of the review statuses (see review protocol) |
| `intervals` | yes | List; empty only for `video` granularity |
| `label` | video only | `real`, `fake` or `unknown` |
| `frame_width`, `frame_height` | optional | Positive integers supplied together |
| `fps` | optional | Positive finite number; nominal rate only |
| `variable_frame_rate` | optional | Boolean |
| `frame_count` | optional | Positive integer |
| `annotation_tool` | optional | Mapping with non-empty `name` (and optional version) |
| `identity_id`, `dataset_origin` | optional | Opaque grouping tokens for leakage checks |

### Interval fields

| Field | Required | Meaning |
|---|---|---|
| `interval_id` | yes | Opaque identifier, unique within the document |
| `start_seconds`, `end_seconds` | yes | Finite non-negative numbers |
| `label` | yes | `real`, `fake` or `unknown` |
| `annotation_source` | yes | Non-empty provenance string |
| `evidence_reference` | yes | Opaque evidence token; never a secret or raw path |
| `start_frame`, `end_frame` | optional | Non-negative integers within `frame_count` when known |
| `manipulation_category` | optional | Opaque category supplied by the dataset; no vocabulary is invented |
| `uncertainty` | optional | Number in `[0, 1]`; can be made mandatory by policy |
| `review_status` | optional | Per-interval review state |

## 4. Interval Semantics

- **`inclusive`** (canonical, matches the Phase 3H.3 segment convention): `start` and `end` are the first and last included positions. A one-frame interval has equal bounds. `duration = end - start` is a span: a single frame has duration `0.0`.
- **`half_open`**: `start` is included, `end` is the exclusive boundary. `end` must be strictly greater than `start` for both seconds and frame bounds.
- Conversion between conventions is **never automatic**. A dataset that documents half-open intervals keeps that convention; converting to the Phase 3H.3 inclusive representation for future evaluation must be an explicit, documented step.
- Timestamps are always relative to the **original video**, never to a clip or a resized stream.
- Under constant frame rate, `timestamp(frame) = frame / fps`. When `fps` is supplied, frame/timestamp inconsistency is reported as a warning, never silently corrected. With `variable_frame_rate = true`, supplied timestamps are authoritative and frame indices are advisory.
- **Irregular sampling** is allowed: intervals need not be uniformly spaced or sorted in the document; normalization sorts them only after validation.
- **Overlaps** are represented by simply listing overlapping intervals:
  - same label and same category: permitted (`info`);
  - different labels or different non-null categories: conflict requiring adjudication (`error`);
  - same label, different annotation sources: warning requiring review.
- **Unknown/ambiguous** intervals are represented with `label: "unknown"` and/or `uncertainty > 0` and a review status of `ambiguous` or `requires_adjudication`. They are never dropped or converted to `real`.
- **Granularity is explicit.** A video-level label is never expanded into frame-level intervals. `video` granularity must carry an empty interval list; `segment`/`frame` granularity requires at least one interval, and `frame` granularity requires frame bounds on every interval.
- Datasets that only supply video-level labels can therefore be represented honestly, but they cannot produce frame-level ground truth until someone actually annotates segments.

## 5. Validation Findings

`validate_annotation_document` is deterministic and never repairs data. Findings carry severity (`error`, `warning`, `info`), a code, a message, the affected field/interval and remediation guidance. Error codes include:

`unsupported_schema`, `unsupported_schema_version`, `missing_field`, `invalid_identifier`, `invalid_type`, `invalid_file_checksum`, `negative_timestamp`, `reversed_interval`, `empty_half_open_interval`, `interval_exceeds_duration`, `invalid_frame_index`, `unsupported_label`, `unsupported_granularity`, `unsupported_interval_convention`, `unsupported_timestamp_reference`, `invalid_review_status`, `invalid_timestamp_format`, `duplicate_interval_id`, `duplicate_interval`, `conflicting_label_overlap`, `conflicting_category_overlap`, `video_granularity_invented_intervals`, `missing_intervals`, `frame_granularity_requires_frame_indices`, `missing_uncertainty` (when required).

Warning/info codes include `frame_timestamp_inconsistency`, `frame_timestamp_check_skipped`, `overlap_different_sources`, `permitted_overlap`, `uncertainty_not_provided` and `annotation_timestamp_without_timezone`.

## 6. Normalization

`normalize_annotation_document` runs only after a document is valid. It performs exactly two documented transformations: intervals are sorted by `(start_seconds, end_seconds, interval_id)` and the result is round-tripped through JSON. No value is filled, clipped, relabelled or converted. Invalid documents raise instead of being corrected.

## 7. Quality Summary and Coverage

`summarize_annotation_quality` reports review-status counts, unresolved interval IDs, unknown-label counts and a span-coverage fraction over the declared duration. Coverage is capped at `1.0` and is explicitly not frame coverage and not a correctness measure.

## 8. Multi-Annotation Comparison

`compare_annotation_sets(reference, candidate, iou_threshold=0.5)` performs deterministic greedy one-to-one matching by descending interval IoU and reports matched pairs, boundary deltas, label agreement, missing reference IDs, extra candidate IDs and mean matched IoU. IoU is computed on the numeric ranges; mixed boundary conventions raise `AnnotationMappingError`. Zero-length ranges have IoU `1.0` only when identical.

No inter-annotator reliability statistic is produced. Agreement is a data-quality measure, not model performance, and requires independent real annotations to mean anything.

## 9. Mapping to the Phase 3H.3 Representation

`map_intervals_to_sampled_frames(document, sampled_frame_indices, sampled_timestamps_seconds=...)` maps validated ground-truth intervals onto an explicit sampled frame list:

- frame bounds are used when present, otherwise timestamps (supplied, or `frame_index / fps` when fps is known);
- a frame outside every interval is labelled `None` (unannotated), never `real`;
- overlapping intervals with different labels yield an explicit `conflict` marker;
- intervals that cannot be mapped are reported by ID instead of being guessed;
- irregular timestamps, missing frames and incomplete clips are handled because the sampled list is supplied verbatim.

The Phase 3H.3 predicted representation remains `SuspiciousTemporalSegment` with inclusive timestamps. Ground-truth intervals and predicted segments are deliberately different types and are never conflated. Future evaluation metrics (documented, not computed here): temporal IoU, segment precision/recall, frame-level precision/recall, boundary localization error, false-positive duration, false-negative duration and per-category metrics where labels support them.

## 10. Limitations

- No real temporal annotation exists in this checkout.
- Overlap policy is a software policy, not an adjudicated research standard.
- Category vocabularies are dataset-defined and unverified.
- Frame/timestamp consistency is a warning because variable-FPS decoders differ.
- No metric is computed without authorized ground truth and model predictions.
