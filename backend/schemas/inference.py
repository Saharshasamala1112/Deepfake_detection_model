"""Structured API response schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class HealthResponse(_OpenModel):
    status: Literal["ok"]
    project: str
    version: str
    supported_capability: str
    checkpoint: str
    checkpoint_exists: bool
    device: str


class AnalyzeResponse(_OpenModel):
    status: Literal["success", "error", "not_supported"]
    type: str
    filename: Optional[str] = None
    prediction: Optional[str] = None
    fake_probability: Optional[float] = None
    real_probability: Optional[float] = None
    confidence: Optional[float] = None
    threshold: Optional[float] = None
    model: Optional[str] = None
    inference_time_ms: Optional[float] = None
    explanation: Optional[str] = None
    error_type: Optional[str] = None
    error: Optional[str] = None
    artifacts: Dict[str, Any] = {}
    # Phase 3F additive forensic evidence. All defaults are None so the
    # existing Phase 0 fields and semantics remain authoritative.
    forensics: Optional[Dict[str, Any]] = None
    components: Optional[Dict[str, Any]] = None
    processing: Optional[Dict[str, Any]] = None
    limitations: Optional[List[str]] = None
    provenance: Optional[Dict[str, Any]] = None
    robustness_preview: Optional[Dict[str, Any]] = None


class ApiError(_OpenModel):
    status: Literal["error"]
    type: str
    error_type: str
    error: str
    detail: Optional[str] = None


__all__ = ["AnalyzeResponse", "ApiError", "HealthResponse"]
