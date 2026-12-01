"""Environment-backed Phase 0 configuration helpers.

No secret values are defined here. All paths can be overridden with environment
variables prefixed with ``INDICDEEPGUARD_``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _default_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return Path(value).expanduser()


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc
    if not 0.0 < parsed < 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {parsed}")
    return parsed


def _env_positive_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {parsed}")
    return parsed


def _env_positive_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {parsed}")
    return parsed


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Phase 0 application."""

    root: Path
    checkpoint_path: Path
    output_dir: Path
    report_dir: Path
    threshold: float
    max_upload_mb: float
    force_cpu: bool
    allowed_image_extensions: tuple[str, ...]
    allowed_image_mime_types: tuple[str, ...]
    max_image_width: int
    max_image_height: int
    max_image_pixels: int

    @classmethod
    def from_env(cls) -> "Settings":
        root = _default_root()
        return cls(
            root=root,
            checkpoint_path=_env_path(
                "INDICDEEPGUARD_CHECKPOINT", root / "best_model.pth"
            ),
            output_dir=_env_path(
                "INDICDEEPGUARD_OUTPUT_DIR", root / "outputs"
            ),
            report_dir=_env_path(
                "INDICDEEPGUARD_REPORT_DIR", root / "reports"
            ),
            threshold=_env_float("INDICDEEPGUARD_THRESHOLD", 0.5),
            max_upload_mb=_env_positive_float(
                "INDICDEEPGUARD_MAX_UPLOAD_MB", 25.0
            ),
            force_cpu=_env_bool("INDICDEEPGUARD_FORCE_CPU", False),
            allowed_image_extensions=(
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".tiff",
            ),
            allowed_image_mime_types=(
                "image/jpeg",
                "image/png",
                "image/bmp",
                "image/tiff",
            ),
            max_image_width=_env_positive_int("INDICDEEPGUARD_MAX_IMAGE_WIDTH", 4096),
            max_image_height=_env_positive_int("INDICDEEPGUARD_MAX_IMAGE_HEIGHT", 4096),
            max_image_pixels=_env_positive_int("INDICDEEPGUARD_MAX_IMAGE_PIXELS", 8_000_000),
        )

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def get_settings() -> Settings:
    return Settings.from_env()


def resolve_against_root(path: Optional[str | Path], settings: Optional[Settings] = None) -> Path:
    """Resolve a user-supplied path; relative paths resolve against repo root."""

    active = settings or get_settings()
    candidate = Path(path) if path is not None else active.checkpoint_path
    candidate = candidate.expanduser()
    return candidate if candidate.is_absolute() else active.root / candidate


__all__ = ["Settings", "get_settings", "resolve_against_root"]
