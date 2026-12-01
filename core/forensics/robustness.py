"""Deterministic, in-memory robustness transforms for forensic software tests.

These helpers apply image transforms to caller-supplied arrays. They never read
or write source files, never produce accuracy or degradation metrics, and never
turn a transformed image into a REAL/FAKE decision.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

ROBUSTNESS_PROVENANCE = "core.forensics.robustness:deterministic_in_memory_transform"

TRANSFORM_NAMES = (
    "jpeg",
    "resize",
    "downscale",
    "upscale",
    "blur",
    "noise",
    "brightness",
    "contrast",
    "sharpen",
)

INTERPOLATIONS = ("nearest", "linear", "cubic", "area")

ROBUSTNESS_CLAIM_BOUNDARY = (
    "Transforms are deterministic preprocessing probes only. They are not "
    "robustness evidence, accuracy measurements, performance degradation "
    "estimates or model predictions without an authorized labelled experiment."
)


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _is_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


@dataclass(frozen=True)
class TransformSpec:
    """One deterministic transform and all parameters needed to reproduce it."""

    name: str
    seed: int = 0
    quality: int = 95
    size: tuple[int, int] | None = None  # cv2 dsize: (width, height)
    scale: float | None = None
    sigma: float = 1.0
    kernel_size: int = 3
    noise_std: float = 5.0
    brightness_delta: float = 10.0
    contrast_factor: float = 1.1
    sharpen_strength: float = 0.5
    interpolation: str = "linear"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or self.name not in TRANSFORM_NAMES:
            raise ValueError(
                "transform name must be one of " + ", ".join(TRANSFORM_NAMES)
            )
        if not _is_int(self.seed) or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an integer between 0 and 2^32-1")
        if not _is_int(self.quality) or not 1 <= self.quality <= 100:
            raise ValueError("quality must be an integer between 1 and 100")
        if self.size is not None:
            if (
                not isinstance(self.size, (tuple, list))
                or len(self.size) != 2
                or not all(_is_int(value) and value > 0 for value in self.size)
            ):
                raise ValueError("size must be (width, height) positive integers")
            object.__setattr__(self, "size", (int(self.size[0]), int(self.size[1])))
        if self.scale is not None:
            if not _is_number(self.scale) or not math.isfinite(float(self.scale)):
                raise ValueError("scale must be a finite number or None")
            number = float(self.scale)
            if self.name == "downscale" and not 0.0 < number < 1.0:
                raise ValueError("downscale requires 0 < scale < 1")
            if self.name == "upscale" and number <= 1.0:
                raise ValueError("upscale requires scale > 1")
            if self.name not in {"downscale", "upscale"} and number <= 0.0:
                raise ValueError("scale must be positive")
            object.__setattr__(self, "scale", number)
        if not _is_number(self.sigma) or not math.isfinite(float(self.sigma)) or self.sigma <= 0:
            raise ValueError("sigma must be a positive finite number")
        object.__setattr__(self, "sigma", float(self.sigma))
        if not _is_int(self.kernel_size) or self.kernel_size < 3 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be an odd integer of at least 3")
        if not _is_number(self.noise_std) or not math.isfinite(float(self.noise_std)) or self.noise_std < 0:
            raise ValueError("noise_std must be a non-negative finite number")
        object.__setattr__(self, "noise_std", float(self.noise_std))
        for name in ("brightness_delta", "sharpen_strength"):
            value = getattr(self, name)
            if not _is_number(value) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
            object.__setattr__(self, name, float(value))
        if self.sharpen_strength < 0.0:
            raise ValueError("sharpen_strength must be non-negative")
        if not _is_number(self.contrast_factor) or not math.isfinite(float(self.contrast_factor)):
            raise ValueError("contrast_factor must be a finite number")
        object.__setattr__(self, "contrast_factor", float(self.contrast_factor))
        if self.contrast_factor <= 0.0:
            raise ValueError("contrast_factor must be positive")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(
                "interpolation must be one of " + ", ".join(INTERPOLATIONS)
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "seed": self.seed,
            "quality": self.quality,
            "size": list(self.size) if self.size is not None else None,
            "scale": self.scale,
            "sigma": self.sigma,
            "kernel_size": self.kernel_size,
            "noise_std": self.noise_std,
            "brightness_delta": self.brightness_delta,
            "contrast_factor": self.contrast_factor,
            "sharpen_strength": self.sharpen_strength,
            "interpolation": self.interpolation,
        }


@dataclass(frozen=True)
class TransformResult:
    """One applied transform plus reproducible before/after metadata."""

    name: str
    image: np.ndarray
    metadata: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.image, np.ndarray):
            raise TypeError("image must be a NumPy array")
        self.image.setflags(write=False)

    def to_dict(self, *, include_image: bool = False) -> dict[str, Any]:
        payload = dict(self.metadata)
        payload["status"] = "COMPLETED"
        if include_image:
            payload["image"] = self.image.tolist()
        return payload


@dataclass(frozen=True)
class RobustnessResult:
    """Chained deterministic transforms with no inference or metric calculation."""

    status: str
    source_shape: tuple[int, ...]
    source_sha256: str
    final_image: np.ndarray
    transforms: tuple[TransformResult, ...]

    def __post_init__(self) -> None:
        if self.status not in {"COMPLETED", "BLOCKED"}:
            raise ValueError("status must be COMPLETED or BLOCKED")
        if not isinstance(self.final_image, np.ndarray):
            raise TypeError("final_image must be a NumPy array")
        self.final_image.setflags(write=False)
        for item in self.transforms:
            if not isinstance(item, TransformResult):
                raise ValueError("transforms entries must be TransformResult instances")

    @property
    def final_shape(self) -> tuple[int, ...]:
        return tuple(self.final_image.shape)

    def to_dict(self, *, include_images: bool = False) -> dict[str, Any]:
        return {
            "schema": "indicdeepguard_robustness_transform_v1",
            "status": self.status,
            "source_shape": list(self.source_shape),
            "source_sha256": self.source_sha256,
            "final_shape": list(self.final_shape),
            "final_sha256": _sha256(self.final_image),
            "transform_count": len(self.transforms),
            "transforms": [
                item.to_dict(include_image=include_images) for item in self.transforms
            ],
            "provenance": ROBUSTNESS_PROVENANCE,
            "claim_boundary": ROBUSTNESS_CLAIM_BOUNDARY,
        }


def _validate_image(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image pixels must be uint8")
    if image.ndim == 2:
        if image.shape[0] < 4 or image.shape[1] < 4:
            raise ValueError("robustness transforms require an image of at least 4x4 pixels")
    elif image.ndim == 3 and image.shape[2] == 3:
        if image.shape[0] < 4 or image.shape[1] < 4:
            raise ValueError("robustness transforms require an image of at least 4x4 pixels")
    else:
        raise ValueError("image must be shaped (H, W) or (H, W, 3)")
    return np.array(image, copy=True)


def _interpolation(name: str) -> int:
    return {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,
    }[name]


def _resize(image: np.ndarray, spec: TransformSpec, *, default_scale: float) -> np.ndarray:
    height, width = image.shape[:2]
    if spec.size is not None:
        target_width, target_height = spec.size
    else:
        scale = default_scale if spec.scale is None else float(spec.scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("resize scale must be positive and finite")
        target_width = max(1, int(round(width * scale)))
        target_height = max(1, int(round(height * scale)))
    return cv2.resize(
        image,
        (target_width, target_height),
        interpolation=_interpolation(spec.interpolation),
    )


def _jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    if image.ndim == 2:
        ok, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        if not ok:
            raise ValueError("JPEG encoding failed")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    else:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        if not ok:
            raise ValueError("JPEG encoding failed")
        decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        decoded = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    if decoded is None:
        raise ValueError("JPEG decoding failed")
    return decoded


def apply_transform(image: np.ndarray, spec: TransformSpec) -> TransformResult:
    """Apply one deterministic transform to a copied image array."""

    if not isinstance(spec, TransformSpec):
        raise ValueError("spec must be a TransformSpec")
    before = _validate_image(image)
    before_shape = tuple(before.shape)
    before_hash = _sha256(before)

    if spec.name == "jpeg":
        output = _jpeg(before, spec.quality)
    elif spec.name == "resize":
        output = _resize(before, spec, default_scale=1.0)
    elif spec.name == "downscale":
        output = _resize(before, spec, default_scale=0.5)
    elif spec.name == "upscale":
        output = _resize(before, spec, default_scale=2.0)
    elif spec.name == "blur":
        output = cv2.GaussianBlur(
            before, (spec.kernel_size, spec.kernel_size), sigmaX=spec.sigma
        )
    elif spec.name == "noise":
        generator = np.random.default_rng(spec.seed)
        noise = generator.normal(0.0, spec.noise_std, size=before.shape)
        output = np.clip(before.astype(np.float64) + noise, 0.0, 255.0).astype(np.uint8)
    elif spec.name == "brightness":
        output = np.clip(
            before.astype(np.float64) + spec.brightness_delta, 0.0, 255.0
        ).astype(np.uint8)
    elif spec.name == "contrast":
        output = np.clip(
            (before.astype(np.float64) - 128.0) * spec.contrast_factor + 128.0,
            0.0,
            255.0,
        ).astype(np.uint8)
    else:
        blurred = cv2.GaussianBlur(
            before, (spec.kernel_size, spec.kernel_size), sigmaX=spec.sigma
        )
        output = cv2.addWeighted(
            before,
            1.0 + spec.sharpen_strength,
            blurred,
            -spec.sharpen_strength,
            0.0,
        )

    output = np.array(output, copy=True)
    metadata = {
        "before_shape": list(before_shape),
        "before_sha256": before_hash,
        "after_shape": list(output.shape),
        "after_sha256": _sha256(output),
        "seed": spec.seed,
        "parameters": spec.to_dict(),
        "provenance": ROBUSTNESS_PROVENANCE,
        "source_file_modified": False,
        "claim_boundary": ROBUSTNESS_CLAIM_BOUNDARY,
    }
    return TransformResult(name=spec.name, image=output, metadata=metadata)


def apply_robustness_pipeline(
    image: np.ndarray,
    specs: Sequence[TransformSpec] | TransformSpec,
) -> RobustnessResult:
    """Apply one or more deterministic transforms in the declared order."""

    source = _validate_image(image)
    if isinstance(specs, TransformSpec):
        active_specs: Sequence[TransformSpec] = (specs,)
    else:
        active_specs = tuple(specs)
        if not all(isinstance(item, TransformSpec) for item in active_specs):
            raise ValueError("specs must contain TransformSpec instances")
    if not active_specs:
        return RobustnessResult(
            status="BLOCKED",
            source_shape=tuple(source.shape),
            source_sha256=_sha256(source),
            final_image=source,
            transforms=(),
        )

    current = source
    results: list[TransformResult] = []
    for spec in active_specs:
        transformed = apply_transform(current, spec)
        current = np.array(transformed.image, copy=True)
        results.append(transformed)
    return RobustnessResult(
        status="COMPLETED",
        source_shape=tuple(source.shape),
        source_sha256=_sha256(source),
        final_image=current,
        transforms=tuple(results),
    )


def robustness_capability_report() -> dict[str, Any]:
    return {
        "schema": "indicdeepguard_robustness_capability_v1",
        "deterministic_transforms": {
            "implementation_status": "IMPLEMENTED AND TESTED",
            "runtime_status": "SUCCESS",
            "transforms": list(TRANSFORM_NAMES),
            "description": (
                "In-memory JPEG, geometry, blur, noise and intensity transforms with "
                "explicit seeds and before/after geometry."
            ),
            "claim_boundary": ROBUSTNESS_CLAIM_BOUNDARY,
        },
        "robustness_accuracy_or_degradation_metrics": {
            "implementation_status": "NOT IMPLEMENTED",
            "runtime_status": "UNAVAILABLE",
            "description": (
                "No metric is computed without authorized labelled data and a frozen "
                "evaluation protocol."
            ),
        },
    }


__all__ = [
    "INTERPOLATIONS",
    "ROBUSTNESS_CLAIM_BOUNDARY",
    "ROBUSTNESS_PROVENANCE",
    "TRANSFORM_NAMES",
    "RobustnessResult",
    "TransformResult",
    "TransformSpec",
    "apply_robustness_pipeline",
    "apply_transform",
    "robustness_capability_report",
]
