"""Phase 3H.1 typed extracted-frame representation.

A frame extracted by the Phase 3H.1 ingestion pipeline is provenance-linked to
its source video, its sampled position and the sampling/preprocessing configs
used to produce it. The representation is serializable and never invents frame
identities, labels or identities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class ExtractedFrame:
    """One sampled and preprocessed frame with provenance metadata."""

    frame_index: int
    timestamp_seconds: Optional[float]
    source_video_id: str
    source_file_hash: Optional[str]
    source_sample_id: Optional[str]
    sampling_config_hash: Optional[str]
    preprocessing_config_hash: Optional[str]
    file_hash: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_seconds": self.timestamp_seconds,
            "source_video_id": self.source_video_id,
            "source_file_hash": self.source_file_hash,
            "source_sample_id": self.source_sample_id,
            "sampling_config_hash": self.sampling_config_hash,
            "preprocessing_config_hash": self.preprocessing_config_hash,
            "file_hash": self.file_hash,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ExtractedFrame":
        return cls(
            frame_index=int(values["frame_index"]),
            timestamp_seconds=(
                float(values["timestamp_seconds"])
                if values.get("timestamp_seconds") is not None
                else None
            ),
            source_video_id=str(values["source_video_id"]),
            source_file_hash=(
                str(values["source_file_hash"])
                if values.get("source_file_hash") is not None
                else None
            ),
            source_sample_id=(
                str(values["source_sample_id"])
                if values.get("source_sample_id") is not None
                else None
            ),
            sampling_config_hash=(
                str(values["sampling_config_hash"])
                if values.get("sampling_config_hash") is not None
                else None
            ),
            preprocessing_config_hash=(
                str(values["preprocessing_config_hash"])
                if values.get("preprocessing_config_hash") is not None
                else None
            ),
            file_hash=(
                str(values["file_hash"]) if values.get("file_hash") is not None else None
            ),
        )


__all__ = ["ExtractedFrame"]
