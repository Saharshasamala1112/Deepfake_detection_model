"""Thread-safe global cache for the verified visual model.

The autoencoder cache was removed: Phase 0 has no validated autoencoder and
must not invent reconstruction-based scores.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Dict, Optional, Union

import torch

from core.checkpoint import load_model_checkpoint
from core.config import get_settings
from core.model import DeepfakeModel

LOG = logging.getLogger(__name__)

_MODEL_CACHE: Dict[str, DeepfakeModel] = {}
_MODEL_INFO_CACHE: Dict[str, object] = {}
_CACHE_LOCK = threading.Lock()


def get_device(force_cpu: Optional[bool] = None) -> torch.device:
    """Select CPU or CUDA according to configuration and availability."""

    settings = get_settings()
    use_cpu = settings.force_cpu if force_cpu is None else force_cpu
    if not use_cpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def clear_gpu_cache() -> None:
    """Explicitly release cached CUDA allocator memory.

    This is no longer called on every inference request.
    """

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_cache_key(model_path: Union[str, Path], device: torch.device) -> str:
    return f"{Path(model_path).resolve()}:{device.type}:{device.index}"


def _cache_key_for(
    model_path: Optional[Union[str, Path]], device: torch.device
) -> str:
    requested_path = (
        Path(model_path).expanduser().resolve() if model_path is not None else None
    )
    configured_path = os.environ.get("INDICDEEPGUARD_CHECKPOINT")
    if requested_path is not None:
        return get_cache_key(requested_path, device)
    if configured_path:
        return get_cache_key(Path(configured_path).expanduser().resolve(), device)
    return f"default:{device.type}:{device.index}"


def load_model(
    model_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
    force_cpu: Optional[bool] = None,
) -> DeepfakeModel:
    """Load and cache a strictly verified EfficientNet-B0 checkpoint."""

    active_device = device or get_device(force_cpu=force_cpu)
    settings = get_settings()
    requested_path = (
        Path(model_path).expanduser().resolve() if model_path is not None else None
    )
    cache_key = _cache_key_for(model_path, active_device)

    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        LOG.debug("Reusing cached model for %s", cache_key)
        return cached

    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        LOG.info(
            "Loading visual model for %s on %s",
            requested_path or settings.checkpoint_path,
            active_device,
        )
        model = DeepfakeModel(pretrained=False)
        loaded = load_model_checkpoint(
            model, path=requested_path, device=active_device
        )
        model.eval()

        _MODEL_CACHE[cache_key] = model
        _MODEL_INFO_CACHE[cache_key] = loaded
        LOG.info(
            "Loaded compatible checkpoint %s (%s)",
            loaded.checkpoint_path,
            loaded.selection_reason,
        )
        return model


def get_model_info(
    model_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
) -> object:
    """Return provenance information for a cached model."""

    active_device = device or get_device()
    return _MODEL_INFO_CACHE.get(_cache_key_for(model_path, active_device))


def load_autoencoder(*_args, **_kwargs):
    """Explicitly report that Phase 0 has no validated autoencoder."""

    raise NotImplementedError(
        "No validated autoencoder is implemented in Phase 0. "
        "Reconstruction-based scoring is disabled."
    )


def reset_model_cache() -> None:
    """Clear caches; primarily useful for tests."""

    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
        _MODEL_INFO_CACHE.clear()


def print_cache_stats() -> None:
    LOG.info("Model cache size: %d", len(_MODEL_CACHE))
    for key in _MODEL_CACHE:
        LOG.info("  Cached model: %s", key)


__all__ = [
    "clear_gpu_cache",
    "get_cache_key",
    "get_device",
    "get_model_info",
    "load_autoencoder",
    "load_model",
    "print_cache_stats",
    "reset_model_cache",
]
