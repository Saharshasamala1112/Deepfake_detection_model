# Phase 3K — Temporal Localization Evaluation

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/evaluation/temporal_metrics.py`

## 1. Purpose

Define how frame-level and segment-level temporal predictions are evaluated against Phase 3I ground-truth annotations, respecting interval conventions and never treating unannotated regions as authentic.

## 2. Spaces Are Explicit

| Level | Space | Meaning |
|---|---|---|
| Frame | `sampled_frames` | Only sampled frames can be scored; unsampled frames are unknown |
| Segment | `original_video_timeline` | Interval start/end in original-video seconds |

Sparse sampling affects frame-level metrics: a low number is not evidence about unsampled frames. Every report includes the sampling note.

## 3. Frame-Level Metrics

Inputs: aligned ground-truth labels (`real`, `fake`, `unknown`, `conflict`, `None`) and predictions (`real`, `fake`, `None`).

- `None` ground truth = **unannotated**, excluded and counted; never `real`.
- `unknown`/`conflict` (configurable ignore set) = annotated but excluded, counted separately.
- Positive class = `fake`.
- A `None` prediction is an **abstention**: it can create a false negative, never a false positive.
- Reported: precision, recall, F1, frame IoU `TP/(TP+FP+FN)`, coverage, confusion counts, optional ROC-AUC when scores are supplied and both classes exist.
- Undefined metrics are `None` with a `metric_status` entry (`DEFINED`, `UNDEFINED`, `NOT_COMPUTED`).

## 4. Segment-Level Metrics

Inputs: `TemporalInterval` ground truth (Phase 3I) and predictions. Predicted Phase 3H.3 `SuspiciousTemporalSegment` objects convert through `segments_to_intervals`:

- inclusive convention, matching the Phase 3H.3 segment semantics;
- interval IDs combine the clip-scoped segment ID with frame bounds;
- segments without both timestamps are **excluded and reported**, never guessed.

Matching reuses the deterministic greedy IoU matcher from Phase 3I. For each configured IoU threshold:

| Metric | Definition |
|---|---|
| Matched segments (TP) | One-to-one IoU matches |
| Spurious (FP) | Unmatched predictions |
| Missed (FN) | Unmatched ground truth |
| Precision / recall / F1 | From TP/FP/FN (`None` if undefined) |
| Mean matched IoU | Mean over matches |
| Start/end boundary error | Mean absolute start/end delta over matches |
| Detection delay | Mean of `max(0, predicted_start − ground_truth_start)` |

Also reported: ground-truth and predicted union coverage in seconds, excluded ground-truth IDs (label `unknown`), and per-threshold rows with a primary threshold.

## 5. Interval Conventions

- `inclusive` and `half_open` are both supported and must match between ground truth and predictions. Mixed conventions raise `TemporalMetricError`; no silent conversion is done.
- Converting a half-open dataset to the inclusive Phase 3H.3 representation must be an explicit documented step.
- Overlap and IoU are computed on numeric ranges; a zero-length instant has IoU `1.0` only against an identical instant.

## 6. Unknown and Ambiguous Regions

- Ground-truth `unknown` intervals are excluded from matching and listed.
- Frame-level `unknown`/`conflict` labels are excluded from denominators.
- Unannotated frames are counted, never labelled authentic.
- No excluded region is filled by interpolation.

## 7. Future Metrics (Documented, Not Computed)

Temporal IoU over interval unions, segment precision/recall curves, frame-level precision-recall at multiple thresholds, per-manipulation-category metrics and false-positive/false-negative durations. Computing any of them requires authorized annotations and real predictions.

## 8. Limitations

- Matching is greedy IoU, sensitive to the chosen threshold.
- Boundary error and delay are only defined for matched segments.
- Sparse sampling limits frame-level conclusions.
- No real annotation or model exists in this checkout, so no localization performance is claimed.
