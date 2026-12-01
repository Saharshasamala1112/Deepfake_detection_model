"""Audio capability status for Phase 0.

The previous implementation ran mel spectrograms through the image classifier
and used a high-energy heuristic as a fallback. Both are scientifically
invalid, so audio detection is explicitly unsupported until a real speech
model is implemented.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union


def process_audio(path: Union[str, Path], **_kwargs) -> Dict[str, Any]:
    audio_path = Path(path).expanduser()
    return {
        "status": "not_supported",
        "type": "audio",
        "filename": audio_path.name,
        "prediction": None,
        "capability": "audio_deepfake_detection",
        "error_type": "not_supported",
        "explanation": (
            "Audio deepfake detection is not implemented in Phase 0. "
            "No spectrogram-through-image-model or energy heuristic is used."
        ),
    }


__all__ = ["process_audio"]
