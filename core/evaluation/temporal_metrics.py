"""Phase 3K temporal localization metrics for frames and segments.

Frame-level metrics operate in sampled-frame space: only frames that were
actually sampled can be scored, and unsampled frames are unknown, never assumed
authentic. Segment-level metrics operate in original-video timeline space and
reuse the Phase 3I interval contracts and matching utilities, including their
explicit inclusive/half-open boundary conventions.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from core.metrics import roc_auc_score
from core.temporal.segments import SuspiciousTemporalSegment
from data_engineering.temporal_annotations import (
    TemporalInterval,
    compare_annotation_sets,
)

GROUND_TRUTH_FRAME_LABELS = ("real", "fake", "unknown", "conflict")
PREDICTED_FRAME_LABELS = ("real", "fake")

DEFAULT_IGNORE_LABELS = ("unknown", "conflict")

SAMPLING_NOTE = (
    "Frame-level metrics are computed only on sampled frames. Unsampled frames "
    "are unknown and are never treated as authentic."
)

TEMPORAL_CLAIM_BOUNDARY = (
    "Localization metrics compare declared labels and intervals only. Without "
    "authorized annotations and a validated model they are not localization "
    "performance claims."
)


class TemporalMetricError(ValueError):
    """Raised when temporal metric inputs are invalid or incompatible."""


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return round(float(numerator) / float(denominator), 8)


def frame_level_metrics(
    ground_truth: Sequence[Optional[str]],
    predicted: Sequence[Optional[str]],
    *,
    scores: Optional[Sequence[float]] = None,
    ignore_labels: Sequence[str] = DEFAULT_IGNORE_LABELS,
) -> dict[str, Any]:
    """Frame-level precision/recall/F1/IoU in sampled-frame space.

    Ground-truth ``unknown``/``conflict`` labels (and any configured ignore
    labels) are excluded from the metric denominators and counted separately.
    ``None`` ground truth means unannotated and is also excluded, never treated
    as ``real``. A ``None`` prediction is an abstention: it can cause a false
    negative but never a false positive.
    """

    gt = list(ground_truth)
    pred = list(predicted)
    if len(gt) != len(pred):
        raise TemporalMetricError(
            "ground_truth and predicted must have the same length"
        )
    if not gt:
        raise TemporalMetricError("no frames were supplied")
    ignored = set(ignore_labels)
    for value in gt:
        if value is not None and value not in GROUND_TRUTH_FRAME_LABELS:
            raise TemporalMetricError(f"unknown ground-truth label: {value!r}")
    for value in pred:
        if value is not None and value not in PREDICTED_FRAME_LABELS:
            raise TemporalMetricError(f"unknown predicted label: {value!r}")

    tp = tn = fp = fn = 0
    included = 0
    unannotated = 0
    ignored_annotated = 0
    for truth, guess in zip(gt, pred):
        if truth is None:
            unannotated += 1
            continue
        if truth in ignored:
            ignored_annotated += 1
            continue
        included += 1
        positive = truth == "fake"
        called_positive = guess == "fake"
        if positive and called_positive:
            tp += 1
        elif positive and not called_positive:
            fn += 1
        elif not positive and called_positive:
            fp += 1
        else:
            tn += 1

    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (
        round(
            2.0 * precision * recall / (precision + recall), 8
        )
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    roc_auc = None
    if scores is not None:
        score_values = list(scores)
        if len(score_values) != len(gt):
            raise TemporalMetricError("scores must match frame count")
        kept_labels: list[int] = []
        kept_scores: list[float] = []
        for truth, score in zip(gt, score_values):
            if truth is None or truth in ignored:
                continue
            kept_labels.append(1 if truth == "fake" else 0)
            kept_scores.append(float(score))
        if kept_labels and len(set(kept_labels)) > 1:
            roc_auc = roc_auc_score(kept_labels, kept_scores)

    return {
        "schema": "indicdeepguard_frame_localization_metrics_v1",
        "space": "sampled_frames",
        "frame_count": len(gt),
        "included_frame_count": included,
        "unannotated_frame_count": unannotated,
        "ignored_annotated_frame_count": ignored_annotated,
        "excluded_frame_count": unannotated + ignored_annotated,
        "coverage": _ratio(included, len(gt)),
        "confusion": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
        },
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "frame_iou": _ratio(tp, tp + fp + fn),
        "roc_auc": roc_auc,
        "metric_status": {
            "precision": "DEFINED" if precision is not None else "UNDEFINED",
            "recall": "DEFINED" if recall is not None else "UNDEFINED",
            "f1_score": "DEFINED" if f1 is not None else "UNDEFINED",
            "frame_iou": "DEFINED" if tp + fp + fn else "UNDEFINED",
            "roc_auc": (
                "NOT_COMPUTED"
                if scores is None
                else ("DEFINED" if roc_auc is not None else "UNDEFINED")
            ),
        },
        "positive_class": "fake",
        "sampling_note": SAMPLING_NOTE,
        "claim_boundary": TEMPORAL_CLAIM_BOUNDARY,
    }


def segments_to_intervals(
    segments: Sequence[SuspiciousTemporalSegment],
) -> tuple[tuple[TemporalInterval, ...], tuple[str, ...]]:
    """Convert predicted segments to inclusive Phase 3I intervals.

    Segments without both timestamps cannot be placed on the timeline and are
    returned as excluded IDs rather than being guessed.
    """

    intervals: list[TemporalInterval] = []
    excluded: list[str] = []
    for segment in segments:
        if not isinstance(segment, SuspiciousTemporalSegment):
            raise TemporalMetricError(
                "segments must contain SuspiciousTemporalSegment instances"
            )
        if (
            segment.start_timestamp_seconds is None
            or segment.end_timestamp_seconds is None
        ):
            excluded.append(segment.segment_id)
            continue
        intervals.append(
            TemporalInterval(
                interval_id=(
                    f"{segment.segment_id}@{segment.start_frame_index}-"
                    f"{segment.end_frame_index}"
                ),
                start_seconds=segment.start_timestamp_seconds,
                end_seconds=segment.end_timestamp_seconds,
                label="fake",
                interval_convention="inclusive",
                start_frame=segment.start_frame_index,
                end_frame=segment.end_frame_index,
                annotation_source="temporal_localization_prediction",
                evidence_reference=None,
                uncertainty=1.0 - segment.mean_uncalibrated_score,
                review_status=None,
            )
        )
    return tuple(intervals), tuple(excluded)


def _check_conventions(
    ground_truth: Sequence[TemporalInterval],
    predicted: Sequence[TemporalInterval],
) -> None:
    conventions = {interval.interval_convention for interval in ground_truth}
    conventions |= {interval.interval_convention for interval in predicted}
    if len(conventions) > 1:
        raise TemporalMetricError(
            "ground truth and predictions use different interval conventions; "
            "convert them explicitly before evaluation"
        )


def _union_span(intervals: Sequence[TemporalInterval]) -> float:
    if not intervals:
        return 0.0
    ranges = sorted((item.start_seconds, item.end_seconds) for item in intervals)
    total = 0.0
    current_start, current_end = ranges[0]
    for start, end in ranges[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return round(total + (current_end - current_start), 8)


def segment_level_metrics(
    ground_truth: Sequence[TemporalInterval],
    predicted: Sequence[TemporalInterval],
    *,
    iou_thresholds: Sequence[float] = (0.3, 0.5, 0.7),
    primary_threshold: float = 0.5,
) -> dict[str, Any]:
    """Segment-level precision/recall/F1, boundary error and detection delay.

    Ground-truth intervals labelled ``unknown`` are excluded and counted.
    Matching is the deterministic greedy IoU matching from Phase 3I.
    """

    if not iou_thresholds:
        raise TemporalMetricError("at least one IoU threshold is required")
    for value in iou_thresholds:
        if not 0.0 < float(value) <= 1.0:
            raise TemporalMetricError("IoU thresholds must be in (0, 1]")
    if float(primary_threshold) not in {float(v) for v in iou_thresholds}:
        raise TemporalMetricError("primary_threshold must be one of iou_thresholds")
    for interval in list(ground_truth) + list(predicted):
        if not isinstance(interval, TemporalInterval):
            raise TemporalMetricError(
                "intervals must be TemporalInterval instances"
            )
    _check_conventions(ground_truth, predicted)

    excluded_ground_truth_ids = tuple(
        interval.interval_id for interval in ground_truth if interval.label == "unknown"
    )
    included_ground_truth = tuple(
        interval for interval in ground_truth if interval.label != "unknown"
    )

    rows: list[dict[str, Any]] = []
    for threshold in iou_thresholds:
        agreement = compare_annotation_sets(
            included_ground_truth, predicted, iou_threshold=float(threshold)
        )
        tp = agreement.matched_count
        fp = len(agreement.extra_candidate_ids)
        fn = len(agreement.missing_reference_ids)
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        f1 = (
            round(2.0 * precision * recall / (precision + recall), 8)
            if precision is not None
            and recall is not None
            and (precision + recall) > 0
            else None
        )
        delays = [
            max(0.0, float(match.start_delta_seconds))
            for match in agreement.matches
        ]
        rows.append(
            {
                "iou_threshold": float(threshold),
                "matched_segment_count": tp,
                "spurious_segment_count": fp,
                "missed_segment_count": fn,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "mean_matched_iou": agreement.mean_matched_iou,
                "mean_absolute_start_boundary_error_seconds": (
                    round(
                        sum(abs(m.start_delta_seconds) for m in agreement.matches)
                        / len(agreement.matches),
                        8,
                    )
                    if agreement.matches
                    else None
                ),
                "mean_absolute_end_boundary_error_seconds": (
                    round(
                        sum(abs(m.end_delta_seconds) for m in agreement.matches)
                        / len(agreement.matches),
                        8,
                    )
                    if agreement.matches
                    else None
                ),
                "mean_detection_delay_seconds": (
                    round(sum(delays) / len(delays), 8) if delays else None
                ),
                "label_agreement_count": agreement.label_agreement_count,
            }
        )
    primary = next(
        row for row in rows if row["iou_threshold"] == float(primary_threshold)
    )
    return {
        "schema": "indicdeepguard_segment_localization_metrics_v1",
        "space": "original_video_timeline",
        "interval_convention": (
            ground_truth[0].interval_convention if ground_truth else (predicted[0].interval_convention if predicted else None)
        ),
        "ground_truth_count": len(ground_truth),
        "included_ground_truth_count": len(included_ground_truth),
        "excluded_ground_truth_ids": list(excluded_ground_truth_ids),
        "predicted_count": len(predicted),
        "ground_truth_coverage_seconds": _union_span(included_ground_truth),
        "predicted_coverage_seconds": _union_span(predicted),
        "thresholds": rows,
        "primary_threshold": float(primary_threshold),
        "summary": primary,
        "metric_status": {
            "precision": "DEFINED" if primary["precision"] is not None else "UNDEFINED",
            "recall": "DEFINED" if primary["recall"] is not None else "UNDEFINED",
            "f1_score": "DEFINED" if primary["f1_score"] is not None else "UNDEFINED",
        },
        "positive_class": "suspicious (fake) interval",
        "claim_boundary": TEMPORAL_CLAIM_BOUNDARY,
    }


__all__ = [
    "DEFAULT_IGNORE_LABELS",
    "GROUND_TRUTH_FRAME_LABELS",
    "PREDICTED_FRAME_LABELS",
    "SAMPLING_NOTE",
    "TEMPORAL_CLAIM_BOUNDARY",
    "TemporalMetricError",
    "frame_level_metrics",
    "segment_level_metrics",
    "segments_to_intervals",
]
