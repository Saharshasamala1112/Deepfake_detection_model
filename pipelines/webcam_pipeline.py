"""Webcam capability status for Phase 0.

The previous local loop claimed real-time deepfake detection and used the
same unnormalized image path. It is isolated and explicitly unsupported here.
"""

from __future__ import annotations

from typing import Any, Dict


def process_webcam(*_args, **_kwargs) -> Dict[str, Any]:
    return {
        "status": "not_supported",
        "type": "webcam",
        "prediction": None,
        "capability": "real_time_webcam_detection",
        "error_type": "not_supported",
        "explanation": (
            "Real-time webcam detection is not implemented in Phase 0 and is "
            "not part of the inference API."
        ),
    }


def run_webcam_demo() -> Dict[str, Any]:
    return process_webcam()


__all__ = ["process_webcam", "run_webcam_demo"]
