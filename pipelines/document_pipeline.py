"""Document capability status for Phase 0.

Document authenticity is a separate problem from media deepfake detection.
The previous word-count and text-to-image heuristics are removed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union


def process_document(path: Union[str, Path], **_kwargs) -> Dict[str, Any]:
    document_path = Path(path).expanduser()
    return {
        "status": "not_supported",
        "type": "document",
        "filename": document_path.name,
        "prediction": None,
        "capability": "document_authenticity_detection",
        "error_type": "not_supported",
        "explanation": (
            "Document authenticity detection is not implemented in Phase 0. "
            "No word-count or text-to-image heuristic is used."
        ),
    }


__all__ = ["process_document"]
