"""Deterministic suspicious temporal segment decoding for Phase 3H.3.

The decoder never runs a model and never invents scores, frame indices or
timestamps. It converts per-frame localization logits (raw and uncalibrated)
into chronologically ordered intervals over original video frame indices.

Interval convention (explicit):
    ``start_frame_index`` and ``end_frame_index`` are **inclusive** original
    frame indices. ``start_timestamp_seconds`` and ``end_timestamp_seconds`` are
    the timestamps of the first and last included frames. ``duration_seconds``
    is their difference (a span, not a count): one included frame has duration
    ``0.0``. No half-frame extension is applied, so the end timestamp is not an
    exclusive interval boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

import torch
from torch import Tensor

SEGMENT_STATUSES = ("COMPLETE", "PARTIAL_TIMESTAMPS")

SEGMENT_CLAIM_BOUNDARY = (
    "Decoded suspicious interval from uncalibrated frame localization "
    "scores. It is not a calibrated probability, a forensic certainty or a "
    "validated localization against annotated data."
)


class SegmentDecodingError(ValueError):
    """Raised when frame scores, indices, timestamps or config are inconsistent."""


def sigmoid_score(logit: float) -> float:
    """Numerically stable sigmoid of one raw logit (an uncalibrated score)."""

    value = float(logit)
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


@dataclass(frozen=True)
class SegmentDecoderConfig:
    """Thresholds and filters for deterministic segment decoding.

    These are configuration values only. None of them is an experimentally
    validated default.
    """

    score_threshold: float = 0.5
    min_frames: int = 1
    min_duration_seconds: Optional[float] = None
    max_gap_positions: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.score_threshold, bool)
            or not isinstance(self.score_threshold, (int, float))
            or not math.isfinite(float(self.score_threshold))
            or not 0.0 <= float(self.score_threshold) <= 1.0
        ):
            raise ValueError("score_threshold must be a finite number in [0, 1]")
        object.__setattr__(self, "score_threshold", float(self.score_threshold))
        if (
            isinstance(self.min_frames, bool)
            or not isinstance(self.min_frames, int)
            or self.min_frames < 1
        ):
            raise ValueError("min_frames must be a positive integer")
        if self.min_duration_seconds is not None:
            if (
                isinstance(self.min_duration_seconds, bool)
                or not isinstance(self.min_duration_seconds, (int, float))
                or not math.isfinite(float(self.min_duration_seconds))
                or float(self.min_duration_seconds) < 0.0
            ):
                raise ValueError(
                    "min_duration_seconds must be a finite non-negative number or None"
                )
            object.__setattr__(
                self, "min_duration_seconds", float(self.min_duration_seconds)
            )
        if (
            isinstance(self.max_gap_positions, bool)
            or not isinstance(self.max_gap_positions, int)
            or self.max_gap_positions < 0
        ):
            raise ValueError("max_gap_positions must be a non-negative integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_threshold": self.score_threshold,
            "min_frames": self.min_frames,
            "min_duration_seconds": self.min_duration_seconds,
            "max_gap_positions": self.max_gap_positions,
            "threshold_space": "uncalibrated_sigmoid_score",
            "gap_space": "sampled_sequence_positions",
        }


@dataclass(frozen=True)
class SuspiciousTemporalSegment:
    """One reproducible suspicious interval over original video frames."""

    segment_id: str
    start_frame_index: int
    end_frame_index: int
    frame_indices: tuple[int, ...]
    timestamps_seconds: tuple[Optional[float], ...]
    start_timestamp_seconds: Optional[float]
    end_timestamp_seconds: Optional[float]
    valid_frame_count: int
    mean_raw_logit: float
    max_raw_logit: float
    mean_uncalibrated_score: float
    max_uncalibrated_score: float
    score_threshold: float
    decoder_config: dict[str, Any]
    status: str = "COMPLETE"
    claim_boundary: str = SEGMENT_CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if not isinstance(self.segment_id, str) or not self.segment_id.strip():
            raise ValueError("segment_id must be a non-empty string")
        if self.status not in SEGMENT_STATUSES:
            raise ValueError(
                "status must be one of " + ", ".join(SEGMENT_STATUSES)
            )
        if not self.frame_indices:
            raise ValueError("frame_indices must not be empty")
        previous: Optional[int] = None
        for value in self.frame_indices:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("frame_indices must be non-negative integers")
            if previous is not None and value <= previous:
                raise ValueError("frame_indices must be strictly increasing")
            previous = value
        if self.start_frame_index != self.frame_indices[0]:
            raise ValueError("start_frame_index must equal frame_indices[0]")
        if self.end_frame_index != self.frame_indices[-1]:
            raise ValueError("end_frame_index must equal frame_indices[-1]")
        if self.valid_frame_count != len(self.frame_indices):
            raise ValueError("valid_frame_count must equal len(frame_indices)")
        if len(self.timestamps_seconds) != len(self.frame_indices):
            raise ValueError("timestamps_seconds must match frame_indices length")
        for value in self.timestamps_seconds:
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(
                    "timestamps_seconds entries must be finite non-negative numbers or None"
                )
        has_all = all(value is not None for value in self.timestamps_seconds)
        if (self.status == "COMPLETE") != has_all:
            raise ValueError(
                "status must be COMPLETE exactly when every included frame has a timestamp"
            )
        if self.start_timestamp_seconds != self.timestamps_seconds[0]:
            raise ValueError("start_timestamp_seconds must match the first timestamp")
        if self.end_timestamp_seconds != self.timestamps_seconds[-1]:
            raise ValueError("end_timestamp_seconds must match the last timestamp")
        for name in (
            "mean_raw_logit",
            "max_raw_logit",
            "mean_uncalibrated_score",
            "max_uncalibrated_score",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be a finite number")
        if not 0.0 <= self.mean_uncalibrated_score <= 1.0:
            raise ValueError("mean_uncalibrated_score must be in [0, 1]")
        if not 0.0 <= self.max_uncalibrated_score <= 1.0:
            raise ValueError("max_uncalibrated_score must be in [0, 1]")
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1]")
        if not isinstance(self.decoder_config, dict):
            raise ValueError("decoder_config must be a dictionary")

    @property
    def duration_seconds(self) -> Optional[float]:
        """Inclusive timestamp span, or None when a timestamp is missing."""

        if (
            self.start_timestamp_seconds is None
            or self.end_timestamp_seconds is None
        ):
            return None
        return round(
            self.end_timestamp_seconds - self.start_timestamp_seconds, 6
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "status": self.status,
            "start_frame_index": self.start_frame_index,
            "end_frame_index": self.end_frame_index,
            "frame_indices": list(self.frame_indices),
            "timestamps_seconds": list(self.timestamps_seconds),
            "start_timestamp_seconds": self.start_timestamp_seconds,
            "end_timestamp_seconds": self.end_timestamp_seconds,
            "duration_seconds": self.duration_seconds,
            "interval_convention": "inclusive_frame_timestamps",
            "valid_frame_count": self.valid_frame_count,
            "mean_raw_logit": self.mean_raw_logit,
            "max_raw_logit": self.max_raw_logit,
            "mean_uncalibrated_score": self.mean_uncalibrated_score,
            "max_uncalibrated_score": self.max_uncalibrated_score,
            "score_threshold": self.score_threshold,
            "decoder_config": dict(self.decoder_config),
            "claim_boundary": self.claim_boundary,
        }


def _as_logits(frame_logits: Iterable[float] | Tensor) -> list[float]:
    if isinstance(frame_logits, Tensor):
        tensor = frame_logits.detach().cpu()
        if tensor.ndim == 2 and tensor.shape[-1] == 1:
            tensor = tensor.reshape(-1)
        if tensor.ndim != 1:
            raise SegmentDecodingError(
                f"frame_logits must be 1-D (or (T,1)), got {tuple(tensor.shape)}"
            )
        values: Sequence[Any] = tensor.tolist()
    else:
        values = list(frame_logits)
    result: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SegmentDecodingError("frame_logits must contain real numbers")
        number = float(value)
        if not math.isfinite(number):
            raise SegmentDecodingError(
                "frame_logits must be finite; NaN or infinity is not a score"
            )
        result.append(number)
    return result


def _as_mask(mask: Iterable[bool] | Tensor | None, length: int) -> list[bool]:
    if mask is None:
        return [True] * length
    if isinstance(mask, Tensor):
        tensor = mask.detach().cpu()
        if tensor.dtype != torch.bool:
            raise SegmentDecodingError("mask must be a boolean tensor")
        if tensor.ndim == 2 and tensor.shape[0] == 1:
            tensor = tensor[0]
        if tensor.ndim != 1 or tensor.shape[0] != length:
            raise SegmentDecodingError(
                f"mask must have shape ({length},), got {tuple(tensor.shape)}"
            )
        return [bool(value) for value in tensor.tolist()]
    values = list(mask)
    if len(values) != length:
        raise SegmentDecodingError(
            f"mask length {len(values)} does not match {length} frame logits"
        )
    for value in values:
        if not isinstance(value, bool):
            raise SegmentDecodingError("mask entries must be booleans")
    return values


def _as_indices(indices: Sequence[int], length: int) -> list[int]:
    values = list(indices)
    if len(values) != length:
        raise SegmentDecodingError(
            f"frame_indices length {len(values)} does not match {length} frame logits"
        )
    result: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SegmentDecodingError(
                "frame_indices must be non-negative integers"
            )
        result.append(value)
    return result


def _as_timestamps(
    timestamps: Optional[Sequence[Optional[float]]], length: int
) -> list[Optional[float]]:
    if timestamps is None:
        return [None] * length
    values = list(timestamps)
    if len(values) != length:
        raise SegmentDecodingError(
            f"timestamps_seconds length {len(values)} does not match {length} frame logits"
        )
    result: list[Optional[float]] = []
    for value in values:
        if value is None:
            result.append(None)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SegmentDecodingError(
                "timestamps_seconds entries must be numbers or None"
            )
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise SegmentDecodingError(
                "timestamps_seconds entries must be finite and non-negative"
            )
        result.append(number)
    return result


def decode_suspicious_segments(
    frame_logits: Iterable[float] | Tensor,
    *,
    frame_indices: Sequence[int],
    timestamps_seconds: Optional[Sequence[Optional[float]]] = None,
    mask: Iterable[bool] | Tensor | None = None,
    config: SegmentDecoderConfig | None = None,
) -> tuple[SuspiciousTemporalSegment, ...]:
    """Decode suspicious intervals from per-frame localization logits.

    A position is a candidate when its uncalibrated sigmoid score is
    ``>= config.score_threshold`` (inclusive). Candidates merge into one segment
    when at most ``config.max_gap_positions`` valid non-candidate positions lie
    between them. Padded positions are ignored entirely: they neither form nor
    break segments. Segments are returned in chronological order with
    deterministic ``SEG_0000``-style identifiers.
    """

    active = config or SegmentDecoderConfig()
    if not isinstance(active, SegmentDecoderConfig):
        raise SegmentDecodingError("config must be SegmentDecoderConfig or None")

    logits = _as_logits(frame_logits)
    length = len(logits)
    indices = _as_indices(frame_indices, length)
    timestamps = _as_timestamps(timestamps_seconds, length)
    flags = _as_mask(mask, length)

    if length == 0:
        return ()

    valid_positions = [position for position in range(length) if flags[position]]
    if not valid_positions:
        return ()

    for previous, current in zip(valid_positions, valid_positions[1:]):
        if indices[current] <= indices[previous]:
            raise SegmentDecodingError(
                "frame_indices must be strictly increasing among valid positions"
            )
    known = [
        (position, timestamps[position])
        for position in valid_positions
        if timestamps[position] is not None
    ]
    for (_, first), (_, second) in zip(known, known[1:]):
        if second < first:  # type: ignore[operator]
            raise SegmentDecodingError(
                "timestamps_seconds must be non-decreasing among valid positions"
            )

    scores = [sigmoid_score(value) for value in logits]

    runs: list[list[int]] = []
    current_run: list[int] = []
    gap = 0
    for position in valid_positions:
        if scores[position] >= active.score_threshold:
            if current_run and gap <= active.max_gap_positions:
                current_run.append(position)
            else:
                if current_run:
                    runs.append(current_run)
                current_run = [position]
            gap = 0
        else:
            gap += 1
    if current_run:
        runs.append(current_run)

    segments: list[SuspiciousTemporalSegment] = []
    for run in runs:
        if len(run) < active.min_frames:
            continue
        run_timestamps = tuple(timestamps[position] for position in run)
        status = (
            "COMPLETE"
            if all(value is not None for value in run_timestamps)
            else "PARTIAL_TIMESTAMPS"
        )
        duration = (
            round(run_timestamps[-1] - run_timestamps[0], 6)
            if status == "COMPLETE"
            else None
        )
        if active.min_duration_seconds is not None:
            if duration is None:
                raise SegmentDecodingError(
                    "min_duration_seconds requires a timestamp for every included frame"
                )
            if duration < active.min_duration_seconds:
                continue
        run_logits = [logits[position] for position in run]
        run_scores = [scores[position] for position in run]
        segments.append(
            SuspiciousTemporalSegment(
                segment_id=f"SEG_{len(segments):04d}",
                start_frame_index=indices[run[0]],
                end_frame_index=indices[run[-1]],
                frame_indices=tuple(indices[position] for position in run),
                timestamps_seconds=run_timestamps,
                start_timestamp_seconds=run_timestamps[0],
                end_timestamp_seconds=run_timestamps[-1],
                valid_frame_count=len(run),
                mean_raw_logit=round(sum(run_logits) / len(run_logits), 6),
                max_raw_logit=round(max(run_logits), 6),
                mean_uncalibrated_score=round(
                    sum(run_scores) / len(run_scores), 6
                ),
                max_uncalibrated_score=round(max(run_scores), 6),
                score_threshold=active.score_threshold,
                decoder_config=active.to_dict(),
                status=status,
            )
        )
    return tuple(segments)


__all__ = [
    "SEGMENT_CLAIM_BOUNDARY",
    "SEGMENT_STATUSES",
    "SegmentDecoderConfig",
    "SegmentDecodingError",
    "SuspiciousTemporalSegment",
    "decode_suspicious_segments",
    "sigmoid_score",
]
