"""Phase 3H.1 video validation and structured metadata.

Media decoding, input validation and best-effort metadata extraction for the
Phase 3H.1 video ingestion subsystem. The subsystem is read-only: it never
downloads data, accepts terms, contacts owners or writes protected artifacts.

Unavailable metadata is represented by ``None``; explicit zero values are only
reported when the decoder actually observed them. No field is inferred from a
file name or folder name.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2

from core.config import Settings, get_settings

UNKNOWN = "UNKNOWN"
UNAVAILABLE = "UNAVAILABLE"

VIDEO_VALIDATION_STATUSES: tuple[str, ...] = (
    "VALID",
    "MISSING",
    "EMPTY",
    "CORRUPTED",
    "UNSUPPORTED_FORMAT",
    "UNSUPPORTED_CODEC",
    "LIMITS_EXCEEDED",
    "DECODE_FAILED",
    "INVALID",
)

METADATA_STATUSES: tuple[str, ...] = ("EXTRACTED", "UNAVAILABLE")

UNSUPPORTED_CODEC = "UNSUPPORTED_CODEC"

DEFAULT_VIDEO_EXTENSIONS: tuple[str, ...] = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
)


@dataclass(frozen=True)
class VideoLimits:
    """Configurable resource and validation limits for one video operation."""

    max_file_bytes: Optional[int] = None
    max_duration_seconds: Optional[float] = None
    min_frame_width: int = 64
    min_frame_height: int = 64
    max_frames_per_pass: Optional[int] = None
    allowed_extensions: tuple[str, ...] = DEFAULT_VIDEO_EXTENSIONS

    @classmethod
    def from_settings(cls, settings: Optional[Any] = None) -> "VideoLimits":
        """Build limits from the environment-backed application settings."""

        active = settings or get_settings()
        return cls(
            max_file_bytes=(
                int(active.max_video_bytes) if int(active.max_video_bytes) > 0 else None
            ),
            max_duration_seconds=(
                float(active.max_video_duration_seconds)
                if float(active.max_video_duration_seconds) > 0.0
                else None
            ),
            min_frame_width=int(active.min_frame_width),
            min_frame_height=int(active.min_frame_height),
            max_frames_per_pass=(
                int(active.max_frames_per_pass) if int(active.max_frames_per_pass) > 0 else None
            ),
            allowed_extensions=tuple(active.allowed_video_extensions),
        )


@dataclass(frozen=True)
class VideoMetadata:
    """Structured, best-effort metadata for one local video."""

    video_id: str
    path: str
    duration_seconds: Optional[float]
    width: Optional[int]
    height: Optional[int]
    fps: Optional[float]
    frame_count: Optional[int]
    codec: Optional[str]
    pixel_format: Optional[str]
    audio_stream_present: Optional[bool]
    container_format: Optional[str]
    file_size_bytes: Optional[int]
    source_sha256: Optional[str]
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "path": self.path,
            "duration_seconds": self.duration_seconds,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "codec": self.codec,
            "pixel_format": self.pixel_format,
            "audio_stream_present": self.audio_stream_present,
            "container_format": self.container_format,
            "file_size_bytes": self.file_size_bytes,
            "source_sha256": self.source_sha256,
            "status": self.status,
        }


@dataclass(frozen=True)
class VideoValidationResult:
    """Structured validation outcome with meaningful error categories."""

    path: str
    status: str
    errors: tuple[str, ...]
    metadata: Optional[VideoMetadata]

    def is_valid(self) -> bool:
        return self.status == "VALID"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "errors": list(self.errors),
            "metadata": self.metadata.to_dict() if self.metadata is not None else None,
        }


def _sha256_of(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _fourcc_name(value: float) -> Optional[str]:
    code = int(value or 0)
    if code <= 0:
        return None
    try:
        raw = code.to_bytes(4, byteorder="big")
        return raw.decode("ascii", errors="ignore").strip("\x00 ") or None
    except (OverflowError, ValueError):
        return None


def _metadata_from_capture(
    capture: Any, path: Path, file_size: int, source_sha256: str
) -> VideoMetadata:
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_seconds = (
        round(frame_count / fps, 6) if fps > 0.0 and frame_count > 0 else None
    )
    audio_raw = capture.get(cv2.CAP_PROP_AUDIO_STREAM)
    audio_stream_present = None if audio_raw is None or float(audio_raw) < 0 else bool(
        int(audio_raw) > 0
    )
    metadata = VideoMetadata(
        video_id=f"VIDEO_{source_sha256[:16]}",
        path=str(Path(path).resolve()),
        duration_seconds=duration_seconds,
        width=width if width > 0 else None,
        height=height if height > 0 else None,
        fps=fps if fps > 0.0 else None,
        frame_count=frame_count if frame_count > 0 else None,
        codec=_fourcc_name(capture.get(cv2.CAP_PROP_FOURCC)),
        pixel_format=None,
        audio_stream_present=audio_stream_present,
        container_format=None,
        file_size_bytes=file_size,
        source_sha256=source_sha256,
        status="EXTRACTED" if (fps > 0.0 and frame_count > 0) else "UNAVAILABLE",
    )
    return metadata


def validate_video(
    path: str | Path, *, limits: Optional[VideoLimits] = None
) -> VideoValidationResult:
    """Validate one local video and return structured metadata.

    Validation is read-only and bounded by ``limits``. Error categories are
    closed-set statuses on ``VideoValidationResult.status``.
    """

    active_limits = limits or VideoLimits()
    video_path = Path(path).expanduser()
    if not video_path.is_file():
        return VideoValidationResult(
            path=str(video_path),
            status="MISSING",
            errors=(f"video not found: {video_path}",),
            metadata=None,
        )
    file_size = int(video_path.stat().st_size)
    allowed = tuple(
        extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        for extension in active_limits.allowed_extensions
    )
    if allowed and video_path.suffix.lower() not in allowed:
        return VideoValidationResult(
            path=str(video_path),
            status="UNSUPPORTED_FORMAT",
            errors=(f"unsupported video extension: {video_path.suffix!r}",),
            metadata=None,
        )
    if active_limits.max_file_bytes is not None and file_size > int(
        active_limits.max_file_bytes
    ):
        return VideoValidationResult(
            path=str(video_path),
            status="LIMITS_EXCEEDED",
            errors=(
                f"file size {file_size} exceeds configured maximum "
                f"{int(active_limits.max_file_bytes)}",
            ),
            metadata=None,
        )
    if file_size == 0:
        return VideoValidationResult(
            path=str(video_path),
            status="EMPTY",
            errors=("video file is empty",),
            metadata=None,
        )
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            return VideoValidationResult(
                path=str(video_path),
                status="CORRUPTED",
                errors=(f"video could not be opened by OpenCV: {video_path}",),
                metadata=None,
            )
        metadata = _metadata_from_capture(capture, video_path, file_size, _sha256_of(video_path))
        if metadata.status != "EXTRACTED":
            return VideoValidationResult(
                path=str(video_path),
                status="DECODE_FAILED",
                errors=(
                    "missing or invalid video metadata: "
                    f"fps={metadata.fps}, frames={metadata.frame_count}",
                ),
                metadata=metadata,
            )
        if (
            metadata.width is None
            or metadata.height is None
            or metadata.width < active_limits.min_frame_width
            or metadata.height < active_limits.min_frame_height
        ):
            return VideoValidationResult(
                path=str(video_path),
                status="LIMITS_EXCEEDED",
                errors=(
                    f"frame dimensions {metadata.width}x{metadata.height} below configured "
                    f"minimum {active_limits.min_frame_width}x{active_limits.min_frame_height}",
                ),
                metadata=metadata,
            )
        if (
            active_limits.max_duration_seconds is not None
            and metadata.duration_seconds is not None
            and metadata.duration_seconds > float(active_limits.max_duration_seconds)
        ):
            return VideoValidationResult(
                path=str(video_path),
                status="LIMITS_EXCEEDED",
                errors=(
                    f"video duration {metadata.duration_seconds}s exceeds configured "
                    f"maximum {float(active_limits.max_duration_seconds)}s",
                ),
                metadata=metadata,
            )
    finally:
        capture.release()
    return VideoValidationResult(
        path=str(video_path),
        status="VALID",
        errors=(),
        metadata=metadata,
    )


def extract_video_metadata(
    path: str | Path, *, limits: Optional[VideoLimits] = None
) -> VideoMetadata:
    """Return structured metadata for one local video.

    The metadata reflects the read-only decoder and never fills unavailable
    fields with guesses. An empty or undecodable video yields status ``UNAVAILABLE``.
    """

    result = validate_video(path, limits=limits)
    return result.metadata if result.metadata is not None else _unavailable_metadata(
        str(Path(path).expanduser())
    )


def _unavailable_metadata(path: str | Path) -> VideoMetadata:
    token = hashlib.sha256(str(Path(path).expanduser()).encode("utf-8")).hexdigest()[:16]
    return VideoMetadata(
        video_id=f"VIDEO_{token}",
        path=str(Path(path).expanduser()),
        duration_seconds=None,
        width=None,
        height=None,
        fps=None,
        frame_count=None,
        codec=None,
        pixel_format=None,
        audio_stream_present=None,
        container_format=None,
        file_size_bytes=None,
        source_sha256=None,
        status=UNAVAILABLE,
    )


__all__ = [
    "DEFAULT_VIDEO_EXTENSIONS",
    "METADATA_STATUSES",
    "UNSUPPORTED_CODEC",
    "UNAVAILABLE",
    "UNKNOWN",
    "VIDEO_VALIDATION_STATUSES",
    "VideoLimits",
    "VideoMetadata",
    "VideoValidationResult",
    "extract_video_metadata",
    "validate_video",
]
