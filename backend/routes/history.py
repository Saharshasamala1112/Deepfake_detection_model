"""Investigation history and research-contribution endpoints.

History records contain metadata and the (path-stripped) analysis result
only — never uploaded media bytes. Research contributions are consent
records, not dataset admissions: they always start ``PENDING_REVIEW`` with
training/evaluation eligibility false.
"""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query, Request, status

from backend.persistence import (
    create_research_contribution,
    get_investigation,
    list_investigations,
    list_research_contributions,
)

router = APIRouter(tags=["history"])


def _error(status_code: int, error_type: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"error_type": error_type, "error": message},
    )


@router.get("/investigations")
async def list_history(
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    return {"investigations": list_investigations(limit=limit)}


@router.get("/investigations/{investigation_id}")
async def get_history_record(investigation_id: str) -> Dict[str, Any]:
    record = get_investigation(investigation_id)
    if record is None:
        raise _error(
            status.HTTP_404_NOT_FOUND,
            "investigation_not_found",
            "No persisted investigation has that identifier.",
        )
    return record


@router.post("/research/contributions", status_code=status.HTTP_201_CREATED)
async def submit_contribution(request: Request) -> Dict[str, Any]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "invalid_contribution",
            "Request body must be JSON.",
        ) from exc
    if not isinstance(payload, dict):
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "invalid_contribution",
            "Request body must be a JSON object.",
        )
    try:
        record = create_research_contribution(
            filename=str(payload.get("filename") or ""),
            media_sha256=str(payload.get("media_sha256") or ""),
            licence=str(payload.get("licence") or ""),
            consent_scope=str(payload.get("consent_scope") or ""),
            label_source=str(payload.get("label_source") or ""),
            notes=str(payload.get("notes") or "") or None,
        )
    except ValueError as exc:
        raise _error(
            status.HTTP_400_BAD_REQUEST,
            "invalid_contribution",
            str(exc),
        ) from exc
    return record


@router.get("/research/contributions")
async def list_contributions(
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    return {"contributions": list_research_contributions(limit=limit)}


__all__ = ["router"]
