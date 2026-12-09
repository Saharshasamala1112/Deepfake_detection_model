"""Phase 3I temporal annotation schema, validation and quality utilities.

A valid annotation document is not an authorized research annotation. This
module only establishes machine-readable structure and deterministic
validation; research eligibility is decided by
:mod:`data_engineering.annotation_governance`.

Interval convention is explicit and per document:

* ``inclusive``: ``start_seconds``/``end_seconds`` and the frame bounds are the
  first and last included positions. A one-frame interval has equal bounds.
* ``half_open``: ``start`` is included and ``end`` is the exclusive boundary,
  so ``end`` must be strictly greater than ``start``.

Timestamps are always relative to the original video. Clip-relative or
normalized timestamps must be converted by the caller before validation; this
module never guesses a conversion.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

ANNOTATION_SCHEMA = "indicdeepguard_temporal_annotation_v1"
ANNOTATION_SCHEMA_VERSION = "1.0"

ANNOTATION_GRANULARITIES = ("video", "segment", "frame")
ANNOTATION_LABELS = ("real", "fake", "unknown")
INTERVAL_CONVENTIONS = ("inclusive", "half_open")
TIMESTAMP_REFERENCES = ("original_video",)
REVIEW_STATUSES = (
    "unreviewed",
    "reviewed",
    "approved",
    "rejected",
    "ambiguous",
    "requires_adjudication",
)
FINDING_SEVERITIES = ("error", "warning", "info")

IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_DOCUMENT_FIELDS = (
    "schema",
    "schema_version",
    "annotation_id",
    "dataset_id",
    "source_video_id",
    "source_file_sha256",
    "video_duration_seconds",
    "timestamp_reference",
    "annotation_source",
    "annotator_id",
    "annotated_at",
    "granularity",
    "interval_convention",
    "review_status",
    "intervals",
)
OPTIONAL_DOCUMENT_FIELDS = (
    "label",
    "frame_width",
    "frame_height",
    "fps",
    "variable_frame_rate",
    "frame_count",
    "annotation_tool",
    "identity_id",
    "dataset_origin",
)
REQUIRED_INTERVAL_FIELDS = (
    "interval_id",
    "start_seconds",
    "end_seconds",
    "label",
    "annotation_source",
    "evidence_reference",
)
OPTIONAL_INTERVAL_FIELDS = (
    "start_frame",
    "end_frame",
    "manipulation_category",
    "uncertainty",
    "review_status",
)

ANNOTATION_CLAIM_BOUNDARY = (
    "A schema-valid temporal annotation is a software-validated data record, "
    "not a research-authorized annotation. It carries no model performance, "
    "agreement or ground-truth authority claim."
)


class AnnotationValidationError(ValueError):
    """Raised when an annotation document is structurally invalid."""


class AnnotationMappingError(ValueError):
    """Raised when ground-truth intervals cannot be mapped onto sampled frames."""


@dataclass(frozen=True)
class AnnotationFinding:
    """One structured validation finding with severity and remediation."""

    severity: str
    code: str
    message: str
    field: Optional[str] = None
    annotation_id: Optional[str] = None
    interval_id: Optional[str] = None
    remediation: Optional[str] = None

    def __post_init__(self) -> None:
        if self.severity not in FINDING_SEVERITIES:
            raise ValueError(f"unknown finding severity: {self.severity}")
        for name in ("code", "message"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "field": self.field,
            "annotation_id": self.annotation_id,
            "interval_id": self.interval_id,
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class AnnotationValidationResult:
    """Outcome of validating one annotation document."""

    annotation_id: str
    valid: bool
    findings: tuple[AnnotationFinding, ...]
    summary: dict[str, Any]
    normalized: Optional[dict[str, Any]] = None

    @property
    def errors(self) -> tuple[AnnotationFinding, ...]:
        return tuple(item for item in self.findings if item.severity == "error")

    @property
    def warnings(self) -> tuple[AnnotationFinding, ...]:
        return tuple(item for item in self.findings if item.severity == "warning")

    def to_dict(self, *, include_normalized: bool = False) -> dict[str, Any]:
        return {
            "annotation_id": self.annotation_id,
            "valid": self.valid,
            "findings": [item.to_dict() for item in self.findings],
            "summary": dict(self.summary),
            "normalized": self.normalized if include_normalized else None,
            "claim_boundary": ANNOTATION_CLAIM_BOUNDARY,
        }


@dataclass(frozen=True)
class TemporalInterval:
    """A typed temporal interval with an explicit boundary convention."""

    interval_id: str
    start_seconds: float
    end_seconds: float
    label: str
    interval_convention: str = "inclusive"
    start_frame: Optional[int] = None
    end_frame: Optional[int] = None
    manipulation_category: Optional[str] = None
    annotation_source: Optional[str] = None
    evidence_reference: Optional[str] = None
    uncertainty: Optional[float] = None
    review_status: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.interval_id, str) or not self.interval_id.strip():
            raise ValueError("interval_id must be a non-empty string")
        if self.interval_convention not in INTERVAL_CONVENTIONS:
            raise ValueError("interval_convention must be inclusive or half_open")
        for name in ("start_seconds", "end_seconds"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0.0
            ):
                raise ValueError(f"{name} must be a finite non-negative number")
        if self.end_seconds < self.start_seconds:
            raise ValueError("end_seconds must not precede start_seconds")
        if self.interval_convention == "half_open" and self.end_seconds == self.start_seconds:
            raise ValueError("half_open intervals require end_seconds > start_seconds")
        if self.label not in ANNOTATION_LABELS:
            raise ValueError(f"unknown interval label: {self.label}")
        for name in ("start_frame", "end_frame"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if self.start_frame is not None and self.end_frame is not None:
            if self.end_frame < self.start_frame:
                raise ValueError("end_frame must not precede start_frame")
            if (
                self.interval_convention == "half_open"
                and self.end_frame == self.start_frame
            ):
                raise ValueError(
                    "half_open intervals require end_frame > start_frame"
                )
        if self.uncertainty is not None and not 0.0 <= float(self.uncertainty) <= 1.0:
            raise ValueError("uncertainty must be in [0, 1] or None")

    def contains_frame(self, frame_index: int) -> Optional[bool]:
        """Return containment for a frame, or None when frame bounds are absent."""

        if self.start_frame is None or self.end_frame is None:
            return None
        if self.interval_convention == "inclusive":
            return self.start_frame <= frame_index <= self.end_frame
        return self.start_frame <= frame_index < self.end_frame

    def contains_timestamp(self, seconds: float) -> bool:
        if self.interval_convention == "inclusive":
            return self.start_seconds <= seconds <= self.end_seconds
        return self.start_seconds <= seconds < self.end_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "interval_id": self.interval_id,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "label": self.label,
            "manipulation_category": self.manipulation_category,
            "annotation_source": self.annotation_source,
            "evidence_reference": self.evidence_reference,
            "uncertainty": self.uncertainty,
            "review_status": self.review_status,
            "interval_convention": self.interval_convention,
        }


def _finding(
    severity: str,
    code: str,
    message: str,
    *,
    field: Optional[str] = None,
    annotation_id: Optional[str] = None,
    interval_id: Optional[str] = None,
    remediation: Optional[str] = None,
) -> AnnotationFinding:
    return AnnotationFinding(
        severity=severity,
        code=code,
        message=message,
        field=field,
        annotation_id=annotation_id,
        interval_id=interval_id,
        remediation=remediation,
    )


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _check_identifier(
    value: Any,
    field: str,
    annotation_id: Optional[str],
    findings: list[AnnotationFinding],
) -> None:
    if not isinstance(value, str) or not IDENTIFIER_PATTERN.match(value):
        findings.append(
            _finding(
                "error",
                "invalid_identifier",
                f"{field} must match the opaque identifier convention",
                field=field,
                annotation_id=annotation_id,
                remediation="Use an opaque token matching ^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$.",
            )
        )


def _parse_interval(
    raw: Any,
    *,
    index: int,
    annotation_id: str,
    convention: str,
    fps: Optional[float],
    frame_count: Optional[int],
    video_duration: Optional[float],
    require_uncertainty: bool,
    findings: list[AnnotationFinding],
) -> Optional[TemporalInterval]:
    if not isinstance(raw, Mapping):
        findings.append(
            _finding(
                "error",
                "invalid_type",
                f"intervals[{index}] must be a mapping",
                field=f"intervals[{index}]",
                annotation_id=annotation_id,
            )
        )
        return None
    interval_id = raw.get("interval_id")
    if not isinstance(interval_id, str):
        interval_id = None
    for field in REQUIRED_INTERVAL_FIELDS:
        if field not in raw:
            findings.append(
                _finding(
                    "error",
                    "missing_field",
                    f"intervals[{index}] is missing required field {field}",
                    field=f"intervals[{index}].{field}",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
    if interval_id is not None:
        _check_identifier(
            interval_id, f"intervals[{index}].interval_id", annotation_id, findings
        )
    for field in ("annotation_source", "evidence_reference"):
        value = raw.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            findings.append(
                _finding(
                    "error",
                    "invalid_type",
                    f"intervals[{index}].{field} must be a non-empty string",
                    field=f"intervals[{index}].{field}",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
    start = raw.get("start_seconds")
    end = raw.get("end_seconds")
    for name, value in (("start_seconds", start), ("end_seconds", end)):
        if value is None:
            continue
        if not _is_number(value):
            findings.append(
                _finding(
                    "error",
                    "invalid_type",
                    f"intervals[{index}].{name} must be a finite number",
                    field=f"intervals[{index}].{name}",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
        elif float(value) < 0.0:
            findings.append(
                _finding(
                    "error",
                    "negative_timestamp",
                    f"intervals[{index}].{name} must be non-negative",
                    field=f"intervals[{index}].{name}",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
    start_frame = raw.get("start_frame")
    end_frame = raw.get("end_frame")
    for name, value in (("start_frame", start_frame), ("end_frame", end_frame)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            findings.append(
                _finding(
                    "error",
                    "invalid_frame_index",
                    f"intervals[{index}].{name} must be a non-negative integer",
                    field=f"intervals[{index}].{name}",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
        elif frame_count is not None and value >= frame_count:
            findings.append(
                _finding(
                    "error",
                    "invalid_frame_index",
                    f"intervals[{index}].{name}={value} is outside frame_count={frame_count}",
                    field=f"intervals[{index}].{name}",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
    label = raw.get("label")
    if label is not None and label not in ANNOTATION_LABELS:
        findings.append(
            _finding(
                "error",
                "unsupported_label",
                f"intervals[{index}].label {label!r} is not supported",
                field=f"intervals[{index}].label",
                annotation_id=annotation_id,
                interval_id=interval_id,
            )
        )
    review_status = raw.get("review_status")
    if review_status is not None and review_status not in REVIEW_STATUSES:
        findings.append(
            _finding(
                "error",
                "invalid_review_status",
                f"intervals[{index}].review_status {review_status!r} is invalid",
                field=f"intervals[{index}].review_status",
                annotation_id=annotation_id,
                interval_id=interval_id,
            )
        )
    uncertainty = raw.get("uncertainty")
    if uncertainty is None:
        if require_uncertainty:
            findings.append(
                _finding(
                    "error",
                    "missing_uncertainty",
                    f"intervals[{index}] is missing required uncertainty metadata",
                    field=f"intervals[{index}].uncertainty",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
        else:
            findings.append(
                _finding(
                    "info",
                    "uncertainty_not_provided",
                    f"intervals[{index}] has no uncertainty metadata",
                    field=f"intervals[{index}].uncertainty",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
    elif not _is_number(uncertainty) or not 0.0 <= float(uncertainty) <= 1.0:
        findings.append(
            _finding(
                "error",
                "invalid_type",
                f"intervals[{index}].uncertainty must be in [0, 1]",
                field=f"intervals[{index}].uncertainty",
                annotation_id=annotation_id,
                interval_id=interval_id,
            )
        )
    if (
        isinstance(start_frame, int)
        and isinstance(end_frame, int)
        and not isinstance(start_frame, bool)
        and not isinstance(end_frame, bool)
        and end_frame < start_frame
    ):
        findings.append(
            _finding(
                "error",
                "reversed_interval",
                f"intervals[{index}] has end_frame before start_frame",
                field=f"intervals[{index}].end_frame",
                annotation_id=annotation_id,
                interval_id=interval_id,
            )
        )
    if _is_number(start) and _is_number(end):
        if float(end) < float(start):
            findings.append(
                _finding(
                    "error",
                    "reversed_interval",
                    f"intervals[{index}] has end_seconds before start_seconds",
                    field=f"intervals[{index}].end_seconds",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
        elif convention == "half_open" and float(end) == float(start):
            findings.append(
                _finding(
                    "error",
                    "empty_half_open_interval",
                    f"intervals[{index}] is empty under the half_open convention",
                    field=f"intervals[{index}].end_seconds",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
        if video_duration is not None and float(end) > float(video_duration) + 1e-9:
            findings.append(
                _finding(
                    "error",
                    "interval_exceeds_duration",
                    f"intervals[{index}] ends at {end} beyond video duration {video_duration}",
                    field=f"intervals[{index}].end_seconds",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
        if (
            fps is not None
            and isinstance(start_frame, int)
            and not isinstance(start_frame, bool)
            and abs(float(start) - start_frame / fps) > 1.0 / fps
        ):
            findings.append(
                _finding(
                    "warning",
                    "frame_timestamp_inconsistency",
                    f"intervals[{index}] start_seconds does not match start_frame/fps",
                    field=f"intervals[{index}].start_seconds",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
        if (
            fps is not None
            and isinstance(end_frame, int)
            and not isinstance(end_frame, bool)
            and abs(float(end) - end_frame / fps) > 1.0 / fps
        ):
            findings.append(
                _finding(
                    "warning",
                    "frame_timestamp_inconsistency",
                    f"intervals[{index}] end_seconds does not match end_frame/fps",
                    field=f"intervals[{index}].end_seconds",
                    annotation_id=annotation_id,
                    interval_id=interval_id,
                )
            )
    if (
        interval_id is None
        or label not in ANNOTATION_LABELS
        or not _is_number(start)
        or not _is_number(end)
    ):
        return None
    if float(end) < float(start):
        return None
    if convention == "half_open" and float(end) == float(start):
        return None
    for frame_value in (start_frame, end_frame):
        if frame_value is not None and (
            isinstance(frame_value, bool)
            or not isinstance(frame_value, int)
            or frame_value < 0
        ):
            return None
    if isinstance(start_frame, int) and isinstance(end_frame, int):
        if end_frame < start_frame:
            return None
        if convention == "half_open" and end_frame == start_frame:
            return None
    try:
        return TemporalInterval(
            interval_id=interval_id,
            start_seconds=float(start),
            end_seconds=float(end),
            label=str(label),
            interval_convention=convention,
            start_frame=start_frame if isinstance(start_frame, int) else None,
            end_frame=end_frame if isinstance(end_frame, int) else None,
            manipulation_category=(
                raw.get("manipulation_category")
                if isinstance(raw.get("manipulation_category"), str)
                else None
            ),
            annotation_source=(
                raw.get("annotation_source")
                if isinstance(raw.get("annotation_source"), str)
                else None
            ),
            evidence_reference=(
                raw.get("evidence_reference")
                if isinstance(raw.get("evidence_reference"), str)
                else None
            ),
            uncertainty=(
                float(uncertainty) if _is_number(uncertainty) else None
            ),
            review_status=(
                review_status if review_status in REVIEW_STATUSES else None
            ),
        )
    except ValueError:
        # Findings were already recorded; validation never raises for data.
        return None


def _overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> bool:
    return min(end_a, end_b) > max(start_a, start_b)


def validate_annotation_document(
    document: Mapping[str, Any],
    *,
    require_uncertainty: bool = False,
) -> AnnotationValidationResult:
    """Validate one temporal annotation document without repairing it."""

    findings: list[AnnotationFinding] = []
    if not isinstance(document, Mapping):
        raise AnnotationValidationError("annotation document must be a mapping")

    annotation_id = document.get("annotation_id")
    if not isinstance(annotation_id, str) or not annotation_id.strip():
        annotation_id = "UNIDENTIFIED"

    if document.get("schema") != ANNOTATION_SCHEMA:
        findings.append(
            _finding(
                "error",
                "unsupported_schema",
                f"schema must be {ANNOTATION_SCHEMA!r}, got {document.get('schema')!r}",
                field="schema",
                annotation_id=annotation_id,
            )
        )
    if document.get("schema_version") != ANNOTATION_SCHEMA_VERSION:
        findings.append(
            _finding(
                "error",
                "unsupported_schema_version",
                "schema_version must be "
                f"{ANNOTATION_SCHEMA_VERSION!r}, got {document.get('schema_version')!r}",
                field="schema_version",
                annotation_id=annotation_id,
            )
        )
    for field in REQUIRED_DOCUMENT_FIELDS:
        if field not in document:
            findings.append(
                _finding(
                    "error",
                    "missing_field",
                    f"missing required field {field}",
                    field=field,
                    annotation_id=annotation_id,
                )
            )

    _check_identifier(
        document.get("annotation_id"), "annotation_id", annotation_id, findings
    )
    _check_identifier(document.get("dataset_id"), "dataset_id", annotation_id, findings)
    _check_identifier(
        document.get("source_video_id"), "source_video_id", annotation_id, findings
    )
    for field in ("identity_id", "dataset_origin"):
        if field in document:
            _check_identifier(document.get(field), field, annotation_id, findings)
    sha = document.get("source_file_sha256")
    if not isinstance(sha, str) or not SHA256_PATTERN.match(sha):
        findings.append(
            _finding(
                "error",
                "invalid_file_checksum",
                "source_file_sha256 must be 64 lowercase hexadecimal characters",
                field="source_file_sha256",
                annotation_id=annotation_id,
            )
        )
    duration = document.get("video_duration_seconds")
    if not _is_number(duration) or float(duration) <= 0.0:
        findings.append(
            _finding(
                "error",
                "invalid_type",
                "video_duration_seconds must be a positive finite number",
                field="video_duration_seconds",
                annotation_id=annotation_id,
            )
        )
        duration = None
    fps = document.get("fps")
    if fps is not None and (not _is_number(fps) or float(fps) <= 0.0):
        findings.append(
            _finding(
                "error",
                "invalid_type",
                "fps must be a positive finite number when supplied",
                field="fps",
                annotation_id=annotation_id,
            )
        )
        fps = None
    elif fps is not None:
        fps = float(fps)
    if "variable_frame_rate" in document and not isinstance(
        document.get("variable_frame_rate"), bool
    ):
        findings.append(
            _finding(
                "error",
                "invalid_type",
                "variable_frame_rate must be a boolean",
                field="variable_frame_rate",
                annotation_id=annotation_id,
            )
        )
    frame_count = document.get("frame_count")
    if frame_count is not None and (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count < 1
    ):
        findings.append(
            _finding(
                "error",
                "invalid_type",
                "frame_count must be a positive integer when supplied",
                field="frame_count",
                annotation_id=annotation_id,
            )
        )
        frame_count = None
    width = document.get("frame_width")
    height = document.get("frame_height")
    if (width is None) != (height is None):
        findings.append(
            _finding(
                "error",
                "missing_field",
                "frame_width and frame_height must be supplied together",
                field="frame_width",
                annotation_id=annotation_id,
            )
        )
    for name, value in (("frame_width", width), ("frame_height", height)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            findings.append(
                _finding(
                    "error",
                    "invalid_type",
                    f"{name} must be a positive integer",
                    field=name,
                    annotation_id=annotation_id,
                )
            )
    reference = document.get("timestamp_reference")
    if reference not in TIMESTAMP_REFERENCES:
        findings.append(
            _finding(
                "error",
                "unsupported_timestamp_reference",
                "timestamp_reference must be 'original_video'; convert clip-relative "
                "timestamps explicitly before validation",
                field="timestamp_reference",
                annotation_id=annotation_id,
            )
        )
    convention = document.get("interval_convention")
    if convention not in INTERVAL_CONVENTIONS:
        findings.append(
            _finding(
                "error",
                "unsupported_interval_convention",
                "interval_convention must be inclusive or half_open",
                field="interval_convention",
                annotation_id=annotation_id,
            )
        )
        convention = "inclusive"
    granularity = document.get("granularity")
    if granularity not in ANNOTATION_GRANULARITIES:
        findings.append(
            _finding(
                "error",
                "unsupported_granularity",
                "granularity must be video, segment or frame",
                field="granularity",
                annotation_id=annotation_id,
            )
        )
    review_status = document.get("review_status")
    if review_status not in REVIEW_STATUSES:
        findings.append(
            _finding(
                "error",
                "invalid_review_status",
                f"review_status {review_status!r} is invalid",
                field="review_status",
                annotation_id=annotation_id,
            )
        )
    annotated_at = document.get("annotated_at")
    if isinstance(annotated_at, str) and annotated_at.strip():
        try:
            parsed = datetime.fromisoformat(annotated_at.replace("Z", "+00:00"))
        except ValueError:
            findings.append(
                _finding(
                    "error",
                    "invalid_timestamp_format",
                    "annotated_at must be an ISO-8601 timestamp",
                    field="annotated_at",
                    annotation_id=annotation_id,
                )
            )
        else:
            if parsed.tzinfo is None:
                findings.append(
                    _finding(
                        "warning",
                        "annotation_timestamp_without_timezone",
                        "annotated_at has no timezone offset",
                        field="annotated_at",
                        annotation_id=annotation_id,
                    )
                )
    else:
        findings.append(
            _finding(
                "error",
                "invalid_type",
                "annotated_at must be a non-empty ISO-8601 string",
                field="annotated_at",
                annotation_id=annotation_id,
            )
        )
    tool = document.get("annotation_tool")
    if tool is not None:
        if not isinstance(tool, Mapping) or not isinstance(tool.get("name"), str) or not tool.get("name", "").strip():
            findings.append(
                _finding(
                    "error",
                    "invalid_type",
                    "annotation_tool must be a mapping with a non-empty name",
                    field="annotation_tool",
                    annotation_id=annotation_id,
                )
            )
    label = document.get("label")
    if granularity == "video":
        if label not in ANNOTATION_LABELS:
            findings.append(
                _finding(
                    "error",
                    "unsupported_label",
                    "video-level annotations require a document label "
                    "(real, fake or unknown)",
                    field="label",
                    annotation_id=annotation_id,
                )
            )
    elif label is not None and label not in ANNOTATION_LABELS:
        findings.append(
            _finding(
                "error",
                "unsupported_label",
                f"document label {label!r} is not supported",
                field="label",
                annotation_id=annotation_id,
            )
        )

    raw_intervals = document.get("intervals")
    parsed: list[TemporalInterval] = []
    if not isinstance(raw_intervals, list):
        findings.append(
            _finding(
                "error",
                "invalid_type",
                "intervals must be a list",
                field="intervals",
                annotation_id=annotation_id,
            )
        )
        raw_intervals = []
    elif granularity == "video":
        if raw_intervals:
            findings.append(
                _finding(
                    "error",
                    "video_granularity_invented_intervals",
                    "video-level annotations must not carry frame/segment intervals",
                    field="intervals",
                    annotation_id=annotation_id,
                    remediation="Annotate segments separately at segment or frame granularity.",
                )
            )
    elif not raw_intervals:
        findings.append(
            _finding(
                "error",
                "missing_intervals",
                f"{granularity}-level annotations require at least one interval",
                field="intervals",
                annotation_id=annotation_id,
            )
        )

    for index, raw in enumerate(raw_intervals):
        interval = _parse_interval(
            raw,
            index=index,
            annotation_id=annotation_id,
            convention=convention,
            fps=fps,
            frame_count=frame_count,
            video_duration=float(duration) if duration is not None else None,
            require_uncertainty=require_uncertainty,
            findings=findings,
        )
        if interval is None:
            continue
        if granularity == "frame" and (
            interval.start_frame is None or interval.end_frame is None
        ):
            findings.append(
                _finding(
                    "error",
                    "frame_granularity_requires_frame_indices",
                    "frame-level intervals require start_frame and end_frame",
                    field=f"intervals[{index}]",
                    annotation_id=annotation_id,
                    interval_id=interval.interval_id,
                )
            )
        if interval.start_frame is not None and fps is None:
            findings.append(
                _finding(
                    "warning",
                    "frame_timestamp_check_skipped",
                    "frame indices were supplied without fps; timestamp consistency "
                    "was not checked",
                    field=f"intervals[{index}]",
                    annotation_id=annotation_id,
                    interval_id=interval.interval_id,
                )
            )
        parsed.append(interval)

    seen_ids: dict[str, int] = {}
    for index, interval in enumerate(parsed):
        if interval.interval_id in seen_ids:
            findings.append(
                _finding(
                    "error",
                    "duplicate_interval_id",
                    f"interval_id {interval.interval_id} is duplicated",
                    field=f"intervals[{index}].interval_id",
                    annotation_id=annotation_id,
                    interval_id=interval.interval_id,
                )
            )
        seen_ids[interval.interval_id] = index

    for left_index in range(len(parsed)):
        for right_index in range(left_index + 1, len(parsed)):
            left, right = parsed[left_index], parsed[right_index]
            if not _overlap(
                left.start_seconds, left.end_seconds, right.start_seconds, right.end_seconds
            ):
                continue
            same_bounds = (
                left.start_seconds == right.start_seconds
                and left.end_seconds == right.end_seconds
            )
            if same_bounds and left.label == right.label:
                findings.append(
                    _finding(
                        "error",
                        "duplicate_interval",
                        f"intervals {left.interval_id} and {right.interval_id} are duplicates",
                        field=f"intervals[{right_index}]",
                        annotation_id=annotation_id,
                        interval_id=right.interval_id,
                        remediation="Remove the duplicate or merge it explicitly.",
                    )
                )
            elif left.label != right.label:
                findings.append(
                    _finding(
                        "error",
                        "conflicting_label_overlap",
                        f"intervals {left.interval_id} and {right.interval_id} overlap "
                        f"with conflicting labels {left.label!r} and {right.label!r}",
                        field=f"intervals[{right_index}]",
                        annotation_id=annotation_id,
                        interval_id=right.interval_id,
                        remediation="Adjudicate the overlapping annotation.",
                    )
                )
            elif (
                left.manipulation_category is not None
                and right.manipulation_category is not None
                and left.manipulation_category != right.manipulation_category
            ):
                findings.append(
                    _finding(
                        "error",
                        "conflicting_category_overlap",
                        f"intervals {left.interval_id} and {right.interval_id} overlap "
                        "with conflicting manipulation categories",
                        field=f"intervals[{right_index}]",
                        annotation_id=annotation_id,
                        interval_id=right.interval_id,
                        remediation="Adjudicate the overlapping annotation.",
                    )
                )
            elif left.annotation_source != right.annotation_source:
                findings.append(
                    _finding(
                        "warning",
                        "overlap_different_sources",
                        f"intervals {left.interval_id} and {right.interval_id} overlap "
                        "from different annotation sources",
                        field=f"intervals[{right_index}]",
                        annotation_id=annotation_id,
                        interval_id=right.interval_id,
                    )
                )
            else:
                findings.append(
                    _finding(
                        "info",
                        "permitted_overlap",
                        f"intervals {left.interval_id} and {right.interval_id} overlap "
                        "with the same label and category",
                        field=f"intervals[{right_index}]",
                        annotation_id=annotation_id,
                        interval_id=right.interval_id,
                    )
                )

    error_count = sum(1 for item in findings if item.severity == "error")
    warning_count = sum(1 for item in findings if item.severity == "warning")
    summary = {
        "interval_count": len(parsed),
        "error_count": error_count,
        "warning_count": warning_count,
        "info_count": sum(1 for item in findings if item.severity == "info"),
        "granularity": granularity,
        "interval_convention": convention,
        "review_status": (
            review_status if review_status in REVIEW_STATUSES else None
        ),
        "interval_review_statuses": [
            (interval.interval_id, interval.review_status) for interval in parsed
        ],
        "complete": error_count == 0
        and not any(item.code.startswith("missing_") for item in findings),
    }
    normalized = None
    if error_count == 0:
        normalized = {
            **{key: value for key, value in document.items() if key != "intervals"},
            "intervals": [
                {
                    **{
                        key: value
                        for key, value in interval.to_dict().items()
                        if key != "interval_convention"
                    },
                }
                for interval in sorted(
                    parsed, key=lambda item: (item.start_seconds, item.end_seconds, item.interval_id)
                )
            ],
        }
    return AnnotationValidationResult(
        annotation_id=annotation_id,
        valid=error_count == 0,
        findings=tuple(findings),
        summary=summary,
        normalized=normalized,
    )


def annotation_intervals(document: Mapping[str, Any]) -> tuple[TemporalInterval, ...]:
    """Return typed intervals from a document that passes validation."""

    result = validate_annotation_document(document)
    if not result.valid:
        messages = "; ".join(item.message for item in result.errors[:5])
        raise AnnotationValidationError(
            f"annotation document is invalid: {messages}"
        )
    convention = str(document.get("interval_convention", "inclusive"))
    intervals: list[TemporalInterval] = []
    for raw in document.get("intervals", []):
        intervals.append(
            TemporalInterval(
                interval_id=str(raw["interval_id"]),
                start_seconds=float(raw["start_seconds"]),
                end_seconds=float(raw["end_seconds"]),
                label=str(raw["label"]),
                interval_convention=convention,
                start_frame=raw.get("start_frame"),
                end_frame=raw.get("end_frame"),
                manipulation_category=raw.get("manipulation_category"),
                annotation_source=raw.get("annotation_source"),
                evidence_reference=raw.get("evidence_reference"),
                uncertainty=(
                    float(raw["uncertainty"])
                    if raw.get("uncertainty") is not None
                    else None
                ),
                review_status=raw.get("review_status"),
            )
        )
    return tuple(intervals)


def normalize_annotation_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a canonical copy after successful validation.

    Only two documented transformations are applied: intervals are sorted by
    (start, end, id) and no value is changed. Nothing is filled, converted or
    repaired.
    """

    result = validate_annotation_document(document)
    if not result.valid or result.normalized is None:
        raise AnnotationValidationError(
            "normalization requires a valid annotation document; "
            "invalid annotations are never silently corrected"
        )
    return json.loads(json.dumps(result.normalized))


def load_annotation_document(path: str | Path) -> dict[str, Any]:
    """Read one JSON annotation document from an explicit local file."""

    source = Path(path).expanduser()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnnotationValidationError(
            f"could not read annotation document {source}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise AnnotationValidationError("annotation document must be a JSON object")
    return payload


def write_annotation_document(
    document: Mapping[str, Any], path: str | Path, *, overwrite: bool = False
) -> Path:
    """Write a canonical annotation document without overwriting by default."""

    normalized = normalize_annotation_document(document)
    destination = Path(path).expanduser()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Annotation document already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(normalized, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination


def interval_iou(
    a_start: float, a_end: float, b_start: float, b_end: float
) -> float:
    """Intersection-over-union of two numeric ranges.

    Zero-length ranges (single instants) have IoU 1.0 only when identical and
    0.0 otherwise. The convention of the inputs is the caller's responsibility.
    """

    for name, value in (
        ("a_start", a_start),
        ("a_end", a_end),
        ("b_start", b_start),
        ("b_end", b_end),
    ):
        if not _is_number(value) or float(value) < 0.0:
            raise ValueError(f"{name} must be a finite non-negative number")
    a_start, a_end = float(a_start), float(a_end)
    b_start, b_end = float(b_start), float(b_end)
    if a_end < a_start or b_end < b_start:
        raise ValueError("interval end must not precede start")
    a_len = a_end - a_start
    b_len = b_end - b_start
    if a_len == 0.0 and b_len == 0.0:
        return 1.0 if a_start == b_start else 0.0
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = a_len + b_len - inter
    return inter / union if union > 0.0 else 0.0


def temporal_interval_iou(left: TemporalInterval, right: TemporalInterval) -> float:
    """IoU between two typed intervals; mixed conventions are rejected."""

    if left.interval_convention != right.interval_convention:
        raise AnnotationMappingError(
            "cannot compare intervals with different boundary conventions"
        )
    return interval_iou(
        left.start_seconds, left.end_seconds, right.start_seconds, right.end_seconds
    )


@dataclass(frozen=True)
class IntervalMatch:
    reference_id: str
    candidate_id: str
    iou: float
    label_match: bool
    start_delta_seconds: float
    end_delta_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_id": self.reference_id,
            "candidate_id": self.candidate_id,
            "iou": self.iou,
            "label_match": self.label_match,
            "start_delta_seconds": self.start_delta_seconds,
            "end_delta_seconds": self.end_delta_seconds,
        }


@dataclass(frozen=True)
class AgreementReport:
    """Deterministic comparison of two annotation interval sets."""

    matches: tuple[IntervalMatch, ...]
    missing_reference_ids: tuple[str, ...]
    extra_candidate_ids: tuple[str, ...]
    mean_matched_iou: Optional[float]
    label_agreement_count: int
    matched_count: int
    iou_threshold: float
    claim_boundary: str = (
        "Agreement is a data-quality measure between annotation sets, not a "
        "model-performance metric. No inter-annotator reliability claim is made "
        "without independent real annotations."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "matches": [match.to_dict() for match in self.matches],
            "missing_reference_ids": list(self.missing_reference_ids),
            "extra_candidate_ids": list(self.extra_candidate_ids),
            "mean_matched_iou": self.mean_matched_iou,
            "label_agreement_count": self.label_agreement_count,
            "matched_count": self.matched_count,
            "iou_threshold": self.iou_threshold,
            "claim_boundary": self.claim_boundary,
        }


def compare_annotation_sets(
    reference: Sequence[TemporalInterval],
    candidate: Sequence[TemporalInterval],
    *,
    iou_threshold: float = 0.5,
) -> AgreementReport:
    """Greedily match intervals by decreasing IoU, deterministically."""

    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    pairs: list[tuple[float, int, int]] = []
    for left_index, left in enumerate(reference):
        for right_index, right in enumerate(candidate):
            iou = temporal_interval_iou(left, right)
            if iou >= iou_threshold:
                pairs.append((iou, left_index, right_index))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_left: set[int] = set()
    used_right: set[int] = set()
    matches: list[IntervalMatch] = []
    for iou, left_index, right_index in pairs:
        if left_index in used_left or right_index in used_right:
            continue
        left = reference[left_index]
        right = candidate[right_index]
        used_left.add(left_index)
        used_right.add(right_index)
        matches.append(
            IntervalMatch(
                reference_id=left.interval_id,
                candidate_id=right.interval_id,
                iou=round(iou, 6),
                label_match=left.label == right.label,
                start_delta_seconds=round(
                    right.start_seconds - left.start_seconds, 6
                ),
                end_delta_seconds=round(
                    right.end_seconds - left.end_seconds, 6
                ),
            )
        )
    matches.sort(key=lambda match: match.reference_id)
    missing = tuple(
        reference[index].interval_id
        for index in range(len(reference))
        if index not in used_left
    )
    extra = tuple(
        candidate[index].interval_id
        for index in range(len(candidate))
        if index not in used_right
    )
    mean_iou = (
        round(sum(match.iou for match in matches) / len(matches), 6)
        if matches
        else None
    )
    return AgreementReport(
        matches=tuple(matches),
        missing_reference_ids=missing,
        extra_candidate_ids=extra,
        mean_matched_iou=mean_iou,
        label_agreement_count=sum(1 for match in matches if match.label_match),
        matched_count=len(matches),
        iou_threshold=iou_threshold,
    )


def summarize_annotation_quality(document: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize review state and coverage without inventing agreement."""

    result = validate_annotation_document(document)
    intervals = annotation_intervals(document) if result.valid else ()
    review_counts = {status: 0 for status in REVIEW_STATUSES}
    if isinstance(document.get("review_status"), str) and document.get(
        "review_status"
    ) in REVIEW_STATUSES:
        review_counts[str(document["review_status"])] += 1
    for interval in intervals:
        if interval.review_status in review_counts:
            review_counts[interval.review_status] += 1
    duration = document.get("video_duration_seconds")
    coverage = None
    if intervals and _is_number(duration) and float(duration) > 0.0:
        ranges = sorted(
            (interval.start_seconds, interval.end_seconds) for interval in intervals
        )
        merged: list[list[float]] = []
        for start, end in ranges:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        covered = sum(end - start for start, end in merged)
        coverage = round(min(covered / float(duration), 1.0), 6)
    return {
        "annotation_id": document.get("annotation_id"),
        "valid": result.valid,
        "interval_count": len(intervals),
        "review_status_counts": review_counts,
        "unresolved_ids": [
            interval.interval_id
            for interval in intervals
            if interval.review_status
            in {"ambiguous", "requires_adjudication", "rejected", None}
        ],
        "unknown_label_count": sum(
            1 for interval in intervals if interval.label == "unknown"
        ),
        "coverage_fraction": coverage,
        "coverage_note": (
            "Span coverage of the declared video duration, capped at 1.0. It is "
            "not frame coverage and says nothing about annotation correctness."
        ),
        "claim_boundary": ANNOTATION_CLAIM_BOUNDARY,
    }


@dataclass(frozen=True)
class MappedAnnotation:
    """Ground-truth intervals mapped onto an explicitly sampled frame list."""

    frame_indices: tuple[int, ...]
    timestamps_seconds: tuple[Optional[float], ...]
    labels: tuple[Optional[str], ...]
    covered: tuple[bool, ...]
    conflict_frame_indices: tuple[int, ...]
    unannotated_frame_indices: tuple[int, ...]
    unmappable_interval_ids: tuple[str, ...]
    interval_convention: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_indices": list(self.frame_indices),
            "timestamps_seconds": list(self.timestamps_seconds),
            "labels": list(self.labels),
            "covered": list(self.covered),
            "conflict_frame_indices": list(self.conflict_frame_indices),
            "unannotated_frame_indices": list(self.unannotated_frame_indices),
            "unmappable_interval_ids": list(self.unmappable_interval_ids),
            "interval_convention": self.interval_convention,
            "claim_boundary": (
                "Mapped ground-truth intervals for future evaluation only. "
                "Unannotated frames are not labelled real and no metric is computed."
            ),
        }


def map_intervals_to_sampled_frames(
    document: Mapping[str, Any],
    sampled_frame_indices: Sequence[int],
    *,
    sampled_timestamps_seconds: Optional[Sequence[Optional[float]]] = None,
) -> MappedAnnotation:
    """Map validated ground-truth intervals onto sampled frame positions.

    Frame bounds are used when available; otherwise timestamps are used (from
    the supplied sampled timestamps, or ``frame_index / fps`` when fps is
    known). A frame outside every interval is left unannotated (``None``), never
    labelled real. Overlapping intervals with different labels produce an
    explicit conflict marker instead of a silent choice.
    """

    result = validate_annotation_document(document)
    if not result.valid:
        raise AnnotationMappingError(
            "annotation document must be valid before mapping"
        )
    indices = list(sampled_frame_indices)
    for value in indices:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AnnotationMappingError(
                "sampled_frame_indices must be non-negative integers"
            )
    if len(indices) != len(set(indices)):
        raise AnnotationMappingError("sampled_frame_indices must be unique")
    timestamps: list[Optional[float]]
    if sampled_timestamps_seconds is None:
        timestamps = [None] * len(indices)
    else:
        values = list(sampled_timestamps_seconds)
        if len(values) != len(indices):
            raise AnnotationMappingError(
                "sampled_timestamps_seconds must match sampled_frame_indices length"
            )
        timestamps = []
        for value in values:
            if value is None:
                timestamps.append(None)
            elif not _is_number(value) or float(value) < 0.0:
                raise AnnotationMappingError(
                    "sampled timestamps must be finite non-negative numbers or None"
                )
            else:
                timestamps.append(float(value))
    fps = document.get("fps")
    fps = float(fps) if _is_number(fps) and float(fps) > 0.0 else None
    convention = str(document.get("interval_convention", "inclusive"))
    intervals = annotation_intervals(document)

    labels: list[Optional[str]] = []
    covered: list[bool] = []
    conflicts: list[int] = []
    unannotated: list[int] = []
    unmappable: set[str] = set()
    for position, frame_index in enumerate(indices):
        hits: list[TemporalInterval] = []
        for interval in intervals:
            contains = interval.contains_frame(frame_index)
            if contains is None:
                timestamp = timestamps[position]
                if timestamp is None and fps is not None:
                    timestamp = frame_index / fps
                if timestamp is None:
                    unmappable.add(interval.interval_id)
                    continue
                contains = interval.contains_timestamp(timestamp)
            if contains:
                hits.append(interval)
        covered.append(bool(hits))
        if not hits:
            labels.append(None)
            unannotated.append(frame_index)
            continue
        distinct = sorted({interval.label for interval in hits})
        if len(distinct) == 1:
            labels.append(distinct[0])
        else:
            labels.append("conflict")
            conflicts.append(frame_index)
    return MappedAnnotation(
        frame_indices=tuple(indices),
        timestamps_seconds=tuple(timestamps),
        labels=tuple(labels),
        covered=tuple(covered),
        conflict_frame_indices=tuple(conflicts),
        unannotated_frame_indices=tuple(unannotated),
        unmappable_interval_ids=tuple(sorted(unmappable)),
        interval_convention=convention,
    )


__all__ = [
    "ANNOTATION_CLAIM_BOUNDARY",
    "ANNOTATION_GRANULARITIES",
    "ANNOTATION_LABELS",
    "ANNOTATION_SCHEMA",
    "ANNOTATION_SCHEMA_VERSION",
    "INTERVAL_CONVENTIONS",
    "REVIEW_STATUSES",
    "TIMESTAMP_REFERENCES",
    "AgreementReport",
    "AnnotationFinding",
    "AnnotationMappingError",
    "AnnotationValidationError",
    "AnnotationValidationResult",
    "IntervalMatch",
    "MappedAnnotation",
    "TemporalInterval",
    "annotation_intervals",
    "compare_annotation_sets",
    "interval_iou",
    "load_annotation_document",
    "map_intervals_to_sampled_frames",
    "normalize_annotation_document",
    "summarize_annotation_quality",
    "temporal_interval_iou",
    "validate_annotation_document",
    "write_annotation_document",
]
