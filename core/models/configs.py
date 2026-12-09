"""Validated configuration objects for Phase 3B visual models.

Every configuration is explicit and serializable. No constructor downloads
weights or contacts a remote service. ``pretrained=True`` is accepted only as
a request for a caller-supplied local checkpoint; the factory still refuses it
when no verified path is provided.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from core.preprocessing import IMAGE_SIZE

PRETRAINED_PATH_REQUIRED = (
    "pretrained=True requires an explicit, verified local pretrained_weights_path; "
    "automatic weight downloads are disabled"
)


def _validate_identity(model_id: str, version: str) -> None:
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")


def _validate_input_size(input_size: Any) -> tuple[int, int]:
    if not isinstance(input_size, (tuple, list)) or len(input_size) != 2:
        raise ValueError("input_size must be a (height, width) pair")
    height, width = input_size
    if isinstance(height, bool) or isinstance(width, bool):
        raise ValueError("input_size values must be integers")
    if not isinstance(height, int) or not isinstance(width, int):
        raise ValueError("input_size values must be integers")
    if height < 32 or width < 32:
        raise ValueError("input_size values must be at least 32 pixels")
    return (height, width)


def _validate_pretrained(pretrained: Any, path: Any) -> str | None:
    if not isinstance(pretrained, bool):
        raise ValueError("pretrained must be a boolean")
    if path is None:
        return None
    if not isinstance(path, str) or not path.strip():
        raise ValueError("pretrained_weights_path must be a non-empty string or None")
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        raise FileNotFoundError(f"Pretrained weights path does not exist: {candidate}")
    return str(candidate)


@dataclass(frozen=True)
class EfficientNetConfig:
    """Configuration for the unchanged Phase 0 EfficientNet-B0 contract."""

    model_id: str = "efficientnet_b0_v1"
    version: str = "1.0.0"
    input_size: tuple[int, int] = IMAGE_SIZE
    num_classes: int = 1
    pretrained: bool = False
    pretrained_weights_path: str | None = None

    def __post_init__(self) -> None:
        _validate_identity(self.model_id, self.version)
        object.__setattr__(self, "input_size", _validate_input_size(self.input_size))
        if isinstance(self.num_classes, bool) or self.num_classes != 1:
            raise ValueError("EfficientNetConfig preserves the one-logit contract")
        resolved_path = _validate_pretrained(
            self.pretrained, self.pretrained_weights_path
        )
        object.__setattr__(self, "pretrained_weights_path", resolved_path)
        if self.pretrained and resolved_path is None:
            raise ValueError(PRETRAINED_PATH_REQUIRED)
        if self.input_size != IMAGE_SIZE:
            raise ValueError(
                "EfficientNetConfig preserves centralized 128x128 preprocessing; "
                "an alternate input_size is not supported for this baseline"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "input_size": list(self.input_size),
            "num_classes": self.num_classes,
            "pretrained": self.pretrained,
            "pretrained_weights_path": self.pretrained_weights_path,
        }


@dataclass(frozen=True)
class XceptionConfig:
    """Configuration for the new modular Xception-style visual detector."""

    model_id: str = "xception_v1"
    version: str = "1.0.0"
    input_size: tuple[int, int] = IMAGE_SIZE
    num_classes: int = 1
    width_multiplier: float = 1.0
    dropout: float = 0.2
    classifier_hidden: int = 128
    pretrained: bool = False
    pretrained_weights_path: str | None = None

    def __post_init__(self) -> None:
        _validate_identity(self.model_id, self.version)
        object.__setattr__(self, "input_size", _validate_input_size(self.input_size))
        if self.input_size[0] < 64 or self.input_size[1] < 64:
            raise ValueError("XceptionConfig requires input_size of at least 64x64")
        if isinstance(self.num_classes, bool) or self.num_classes != 1:
            raise ValueError("XceptionConfig preserves the one-logit FAKE contract")
        if (
            isinstance(self.width_multiplier, bool)
            or not isinstance(self.width_multiplier, (int, float))
            or not 0.25 <= float(self.width_multiplier) <= 2.0
        ):
            raise ValueError("width_multiplier must be between 0.25 and 2.0")
        object.__setattr__(self, "width_multiplier", float(self.width_multiplier))
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not 0.0 <= float(self.dropout) < 1.0
        ):
            raise ValueError("dropout must be between 0 (inclusive) and 1 (exclusive)")
        object.__setattr__(self, "dropout", float(self.dropout))
        if (
            isinstance(self.classifier_hidden, bool)
            or not isinstance(self.classifier_hidden, int)
            or self.classifier_hidden < 16
        ):
            raise ValueError("classifier_hidden must be an integer of at least 16")
        resolved_path = _validate_pretrained(
            self.pretrained, self.pretrained_weights_path
        )
        object.__setattr__(self, "pretrained_weights_path", resolved_path)
        if self.pretrained and resolved_path is None:
            raise ValueError(PRETRAINED_PATH_REQUIRED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "input_size": list(self.input_size),
            "num_classes": self.num_classes,
            "width_multiplier": self.width_multiplier,
            "dropout": self.dropout,
            "classifier_hidden": self.classifier_hidden,
            "pretrained": self.pretrained,
            "pretrained_weights_path": self.pretrained_weights_path,
        }


def config_from_mapping(model_id: str, values: Mapping[str, Any] | None = None):
    """Build a validated visual config from a JSON/CLI mapping."""

    payload = dict(values or {})
    payload.pop("model_id", None)
    if model_id in {"efficientnet_b0", "efficientnet_b0_v1"}:
        return EfficientNetConfig(**payload)
    if model_id in {"xception_v1", "xception_style_v1"}:
        return XceptionConfig(**payload)
    raise ValueError(f"Unknown Phase 3B model id: {model_id}")


@dataclass(frozen=True)
class TemporalTransformerConfig:
    """Configuration for the Phase 3H.2 temporal transformer encoder."""

    model_id: str = "temporal_transformer_v1"
    version: str = "1.0.0"
    feature_dim: int = 512
    hidden_dim: int = 256
    num_heads: int = 4
    num_layers: int = 2
    feedforward_dim: int = 512
    dropout: float = 0.1
    max_sequence_length: int = 128
    num_classes: int = 1
    pretrained: bool = False
    pretrained_weights_path: str | None = None

    def __post_init__(self) -> None:
        _validate_identity(self.model_id, self.version)
        for name in (
            "feature_dim",
            "hidden_dim",
            "num_heads",
            "num_layers",
            "feedforward_dim",
            "max_sequence_length",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not 0.0 <= float(self.dropout) < 1.0
        ):
            raise ValueError("dropout must be between 0 (inclusive) and 1 (exclusive)")
        object.__setattr__(self, "dropout", float(self.dropout))
        if isinstance(self.num_classes, bool) or self.num_classes != 1:
            raise ValueError("TemporalTransformerConfig preserves the one-logit FAKE contract")
        resolved_path = _validate_pretrained(self.pretrained, self.pretrained_weights_path)
        object.__setattr__(self, "pretrained_weights_path", resolved_path)
        if self.pretrained and resolved_path is None:
            raise ValueError(PRETRAINED_PATH_REQUIRED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "feature_dim": self.feature_dim,
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "feedforward_dim": self.feedforward_dim,
            "dropout": self.dropout,
            "max_sequence_length": self.max_sequence_length,
            "num_classes": self.num_classes,
            "pretrained": self.pretrained,
            "pretrained_weights_path": self.pretrained_weights_path,
        }


@dataclass(frozen=True)
class TemporalGRUConfig:
    """Configuration for the lightweight Phase 3H.2 GRU temporal baseline."""

    model_id: str = "temporal_gru_v1"
    version: str = "1.0.0"
    feature_dim: int = 512
    hidden_dim: int = 256
    num_layers: int = 1
    bidirectional: bool = False
    dropout: float = 0.1
    max_sequence_length: int = 128
    num_classes: int = 1
    pretrained: bool = False
    pretrained_weights_path: str | None = None

    def __post_init__(self) -> None:
        _validate_identity(self.model_id, self.version)
        for name in ("feature_dim", "hidden_dim", "num_layers", "max_sequence_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.bidirectional, bool):
            raise ValueError("bidirectional must be a boolean")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not 0.0 <= float(self.dropout) < 1.0
        ):
            raise ValueError("dropout must be between 0 (inclusive) and 1 (exclusive)")
        object.__setattr__(self, "dropout", float(self.dropout))
        if self.num_layers == 1 and self.dropout > 0.0:
            # torch GRU ignores dropout when num_layers==1; keep config explicit.
            object.__setattr__(self, "dropout", float(self.dropout))
        if isinstance(self.num_classes, bool) or self.num_classes != 1:
            raise ValueError("TemporalGRUConfig preserves the one-logit FAKE contract")
        resolved_path = _validate_pretrained(self.pretrained, self.pretrained_weights_path)
        object.__setattr__(self, "pretrained_weights_path", resolved_path)
        if self.pretrained and resolved_path is None:
            raise ValueError(PRETRAINED_PATH_REQUIRED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "feature_dim": self.feature_dim,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "bidirectional": self.bidirectional,
            "dropout": self.dropout,
            "max_sequence_length": self.max_sequence_length,
            "num_classes": self.num_classes,
            "pretrained": self.pretrained,
            "pretrained_weights_path": self.pretrained_weights_path,
        }


def config_from_mapping(model_id: str, values: Mapping[str, Any] | None = None):
    """Build a validated visual/temporal config from a JSON/CLI mapping."""

    payload = dict(values or {})
    payload.pop("model_id", None)
    if model_id in {"efficientnet_b0", "efficientnet_b0_v1"}:
        return EfficientNetConfig(**payload)
    if model_id in {"xception_v1", "xception_style_v1"}:
        return XceptionConfig(**payload)
    if model_id in {"temporal_transformer_v1"}:
        return TemporalTransformerConfig(**payload)
    if model_id in {"temporal_gru_v1"}:
        return TemporalGRUConfig(**payload)
    raise ValueError(f"Unknown Phase 3B/3H.2 model id: {model_id}")


__all__ = [
    "PRETRAINED_PATH_REQUIRED",
    "EfficientNetConfig",
    "TemporalGRUConfig",
    "TemporalTransformerConfig",
    "XceptionConfig",
    "config_from_mapping",
]
