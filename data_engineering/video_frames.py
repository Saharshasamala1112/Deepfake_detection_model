"""Deterministic, versioned video-to-frame preparation for local datasets.

This module reads already-authorized local videos and writes a small, explicit
set of extracted frames to a separate versioned output directory. It never
modifies an original video, never downloads anything, and never invents a label
or an identity. Frame records inherit all provenance and leakage groups from the
annotated source video.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import cv2

from .manifest import (
    SENTINELS,
    ManifestValidationError,
    compute_file_hash,
    resolve_file_path,
    validate_record,
    validate_records,
)
from .splitting import source_video_id

FRAME_SCHEMA_VERSION = "1.0"


class FrameExtractionError(ValueError):
    """Raised when frame extraction cannot be configured or safely executed."""


@dataclass(frozen=True)
class FrameExtractionConfig:
    """Frozen, hashable configuration for reproducible frame sampling."""

    schema_version: str = FRAME_SCHEMA_VERSION
    version: str = "faceforensics_frame_v1"
    sampling: str = "uniform"
    max_frames_per_video: int = 8
    start_fraction: float = 0.0
    end_fraction: float = 1.0
    image_format: str = "png"
    min_width: int = 64
    min_height: int = 64

    def __post_init__(self) -> None:
        if self.schema_version != FRAME_SCHEMA_VERSION:
            raise FrameExtractionError(
                f"schema_version must be {FRAME_SCHEMA_VERSION!r}"
            )
        if not isinstance(self.version, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.:-]*", self.version
        ):
            raise FrameExtractionError("version must be an opaque identifier token")
        if self.sampling != "uniform":
            raise FrameExtractionError(
                f"Unknown sampling {self.sampling!r}; only 'uniform' is supported"
            )
        if isinstance(self.max_frames_per_video, bool) or not isinstance(
            self.max_frames_per_video, int
        ):
            raise FrameExtractionError("max_frames_per_video must be an integer")
        if self.max_frames_per_video < 1:
            raise FrameExtractionError("max_frames_per_video must be positive")
        for name in ("start_fraction", "end_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise FrameExtractionError(f"{name} must be a number")
            if not 0.0 <= float(value) <= 1.0:
                raise FrameExtractionError(f"{name} must be between 0 and 1")
        if not 0.0 <= float(self.start_fraction) < float(self.end_fraction) <= 1.0:
            raise FrameExtractionError("start_fraction must be less than end_fraction")
        if self.image_format not in {"png", "jpg", "jpeg"}:
            raise FrameExtractionError("image_format must be png, jpg or jpeg")
        if isinstance(self.min_width, bool) or isinstance(self.min_height, bool):
            raise FrameExtractionError("minimum dimensions must be integers")
        if self.min_width < 1 or self.min_height < 1:
            raise FrameExtractionError("minimum dimensions must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "version": self.version,
            "sampling": self.sampling,
            "max_frames_per_video": self.max_frames_per_video,
            "start_fraction": float(self.start_fraction),
            "end_fraction": float(self.end_fraction),
            "image_format": self.image_format,
            "min_width": self.min_width,
            "min_height": self.min_height,
        }

    @property
    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def versioned_name(self) -> str:
        return f"{self.version}_{self.config_hash[:12]}"


@dataclass
class FrameExtractionResult:
    """Outcome of one bounded frame-extraction pass."""

    status: str
    frames: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "frame_count": len(self.frames),
            "failures": list(self.failures),
            "report": dict(self.report),
        }


def _selected_indices(frame_count: int, config: FrameExtractionConfig) -> list[int]:
    if frame_count <= config.max_frames_per_video:
        return list(range(frame_count))
    start = int(round(frame_count * float(config.start_fraction)))
    end = min(frame_count - 1, int(round(frame_count * float(config.end_fraction))) - 1)
    if end < start:
        end = start
    span = end - start
    if span + 1 <= config.max_frames_per_video:
        return list(range(start, end + 1))
    if config.max_frames_per_video == 1:
        return [start]
    return sorted(
        {
            int(round(start + (index * span) / (config.max_frames_per_video - 1)))
            for index in range(config.max_frames_per_video)
        }
    )


def _safe_folder(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.:-]", "_", value)
    return cleaned[:80] or "UNKNOWN_SOURCE"


def _assert_no_overlap(output_dir: Path, source_paths: Iterable[Path]) -> None:
    for source in source_paths:
        if output_dir == source or output_dir in source.parents:
            raise FrameExtractionError(
                f"output directory {output_dir} would contain original media {source}; "
                "original files must never be modified"
            )


def extract_frames(
    records: Iterable[Mapping[str, Any]],
    *,
    config: FrameExtractionConfig,
    output_dir: Path,
    base_dir: Optional[Path] = None,
    overwrite: bool = False,
) -> FrameExtractionResult:
    """Extract a bounded, deterministic frame set from annotated video records."""

    normalized = validate_records(records)
    destination_root = Path(output_dir).expanduser().resolve()
    source_paths = [
        resolve_file_path(record, base_dir).resolve() for record in normalized
    ]
    _assert_no_overlap(destination_root, source_paths)
    versioned_dir = destination_root / config.versioned_name()
    versioned_dir.mkdir(parents=True, exist_ok=True)

    frames: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    extension = "jpg" if config.image_format in {"jpg", "jpeg"} else "png"

    for record, source_path in zip(normalized, source_paths):
        sample_id = str(record["sample_id"])
        if record["modality"] != "video":
            failures.append(
                {"sample_id": sample_id, "reason": "record modality is not video"}
            )
            continue
        if not source_path.is_file():
            failures.append({"sample_id": sample_id, "reason": "source video missing"})
            continue
        if record["file_hash"] not in SENTINELS:
            try:
                actual_hash = compute_file_hash(source_path)
            except OSError as exc:
                failures.append(
                    {"sample_id": sample_id, "reason": f"hash read failed: {exc}"}
                )
                continue
            if actual_hash != record["file_hash"]:
                failures.append(
                    {"sample_id": sample_id, "reason": "source SHA-256 mismatch"}
                )
                continue

        capture = cv2.VideoCapture(str(source_path))
        if not capture.isOpened():
            failures.append(
                {"sample_id": sample_id, "reason": "video could not be decoded"}
            )
            continue
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or frame_count <= 0:
            capture.release()
            failures.append(
                {
                    "sample_id": sample_id,
                    "reason": f"invalid video metadata: fps={fps}, frames={frame_count}",
                }
            )
            continue

        indices = _selected_indices(frame_count, config)
        source_folder = versioned_dir / _safe_folder(sample_id)
        source_folder.mkdir(parents=True, exist_ok=True)
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                failures.append(
                    {
                        "sample_id": sample_id,
                        "reason": f"frame {index} could not be decoded",
                    }
                )
                continue
            if frame.ndim != 3 or frame.shape[2] != 3:
                failures.append(
                    {
                        "sample_id": sample_id,
                        "reason": f"frame {index} is not a 3-channel image",
                    }
                )
                continue
            height, width = int(frame.shape[0]), int(frame.shape[1])
            if width < config.min_width or height < config.min_height:
                failures.append(
                    {
                        "sample_id": sample_id,
                        "reason": (
                            f"frame {index} dimensions {width}x{height} below configured minimum"
                        ),
                    }
                )
                continue

            destination = source_folder / f"frame_{index:06d}.{extension}"
            if destination.exists() and not overwrite:
                failures.append(
                    {
                        "sample_id": sample_id,
                        "reason": f"frame output exists: {destination}; use --force to replace",
                    }
                )
                continue
            if not cv2.imwrite(str(destination), frame):
                failures.append(
                    {"sample_id": sample_id, "reason": f"frame {index} could not be written"}
                )
                continue
            verification = cv2.imread(str(destination))
            if verification is None or verification.shape[:2] != (height, width):
                destination.unlink(missing_ok=True)
                failures.append(
                    {"sample_id": sample_id, "reason": f"frame {index} failed readback validation"}
                )
                continue

            actual_position = capture.get(cv2.CAP_PROP_POS_FRAMES)
            position_msec = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if position_msec > 0:
                timestamp = round(position_msec / 1000.0, 6)
                timestamp_source = "video_capture_msec"
            else:
                timestamp = round(index / fps, 6)
                timestamp_source = "frame_index_over_fps"
            frame_hash = compute_file_hash(destination)
            frame_token = hashlib.sha256(
                f"{sample_id}:{index}:{frame_hash}".encode("utf-8")
            ).hexdigest()[:20]
            frame_relative = destination.relative_to(destination_root).as_posix()
            metadata = dict(record.get("metadata", {}))
            metadata.update(
                {
                    "label_source": "inherited_from_annotated_source_video",
                    "source_sample_id": sample_id,
                    "source_file_path": str(record["file_path"]),
                    "source_file_hash": record["file_hash"],
                    "source_video_id": source_video_id(record),
                    "frame_index": index,
                    "requested_frame_index": index,
                    "timestamp_seconds": timestamp,
                    "timestamp_source": timestamp_source,
                    "source_video_fps": round(fps, 6),
                    "source_frame_count": frame_count,
                    "source_duration_seconds": round(frame_count / fps, 6),
                    "frame_dimensions": {"width": width, "height": height},
                    "frame_config_hash": config.config_hash,
                    "frame_sampling": config.sampling,
                    "frame_version": config.versioned_name(),
                    "seek_position_delta": round(float(actual_position) - index, 6),
                }
            )
            frame_record: dict[str, Any] = {
                "schema_version": record["schema_version"],
                "sample_id": f"FF_FRAME_{frame_token}_{record['label'][:1].upper()}",
                "file_path": frame_relative,
                "modality": "image",
                "label": record["label"],
                "manipulation_type": record["manipulation_type"],
                "dataset_source": record["dataset_source"],
                "original_source_id": record["original_source_id"],
                "identity_id": record["identity_id"],
                "speaker_id": record["speaker_id"],
                "language": record["language"],
                "dialect": record["dialect"],
                "license": record["license"],
                "consent_status": record["consent_status"],
                "collection_source": record["collection_source"],
                "split_group": record["split_group"],
                "file_hash": frame_hash,
                "metadata": metadata,
            }
            try:
                frames.append(validate_record(frame_record))
            except ManifestValidationError as exc:
                destination.unlink(missing_ok=True)
                failures.append(
                    {"sample_id": sample_id, "reason": f"frame record invalid: {exc}"}
                )
        capture.release()

    if frames and not failures:
        status = "COMPLETED"
    elif frames:
        status = "COMPLETED_WITH_FAILURES"
    else:
        status = "BLOCKED"

    report = {
        "status": status,
        "schema_version": FRAME_SCHEMA_VERSION,
        "config": config.to_dict(),
        "config_hash": config.config_hash,
        "versioned_output_dir": str(versioned_dir),
        "output_base_dir": str(destination_root),
        "video_count": len(normalized),
        "frame_count": len(frames),
        "failure_count": len(failures),
        "failures": failures,
        "claim_boundary": (
            "Extracted frames inherit the source video's labels and groups. They are "
            "not independent identities, source videos or new annotations."
        ),
    }
    return FrameExtractionResult(status=status, frames=frames, failures=failures, report=report)


__all__ = [
    "FRAME_SCHEMA_VERSION",
    "FrameExtractionConfig",
    "FrameExtractionError",
    "FrameExtractionResult",
    "extract_frames",
]
