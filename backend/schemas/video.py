"""Structured API response schema for experimental video analysis."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict


class _OpenModel(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())


class VideoAnalyzeResponse(_OpenModel):
    """Experimental video forensic response.

    There is deliberately no ``prediction``, ``fake_probability`` or
    ``confidence`` field: the models are not trained and independently
    validated, so no verdict is produced.
    """

    status: Literal["experimental", "partial", "blocked"]
    request_id: str
    type: Literal["video"] = "video"
    filename: str
    analysis_mode: str
    capability_status: str
    verdict_available: bool
    verdict_unavailable_reason: Optional[str] = None
    video: Optional[Dict[str, Any]] = None
    processing: Dict[str, Any] = {}
    model_readiness: List[Dict[str, Any]] = []
    clip_classification: List[Dict[str, Any]] = []
    temporal_detail: Dict[str, Any] = {}
    evidence: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    warnings: List[str] = []
    claim_boundary: str


__all__ = ["VideoAnalyzeResponse"]
