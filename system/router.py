"""Extension-based routing with explicit unsupported categories."""

from __future__ import annotations

from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".aac", ".ogg", ".m4a"}
DOCUMENT_EXTENSIONS = {".txt", ".pdf", ".doc", ".docx"}


def route_input(file_path) -> str:
    """Return one of: image, video, audio, document, webcam, unknown."""

    text = str(file_path).strip().lower()
    if text in {"webcam", "camera", "0"}:
        return "webcam"
    extension = Path(text).suffix
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in VIDEO_EXTENSIONS:
        return "video"
    if extension in AUDIO_EXTENSIONS:
        return "audio"
    if extension in DOCUMENT_EXTENSIONS:
        return "document"
    return "unknown"


__all__ = [
    "AUDIO_EXTENSIONS",
    "DOCUMENT_EXTENSIONS",
    "IMAGE_EXTENSIONS",
    "VIDEO_EXTENSIONS",
    "route_input",
]
