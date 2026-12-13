"""Investigation history and research-contribution endpoints.

History records contain metadata and the (path-stripped) analysis result
only — never uploaded media bytes. Research contributions are consent
records, not dataset admissions: they always start ``PENDING_REVIEW`` with
training/evaluation eligibility false.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from backend.persistence import (
    ConflictError,
    create_research_contribution,
    get_investigation,
    list_audit_events,
    list_investigations,
    list_research_contributions,
    review_contribution,
    set_investigation_retention,
)

router = APIRouter(tags=["history"])


def _error(status_code: int, error_type: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"error_type": error_type, "error": message},
    )


def _require_operator(authorization: Optional[str]) -> None:
    """Fail-closed operator gate for destructive/review operations.

    There is no user-auth system in this checkout, so admin actions require
    an operator bearer token configured only in the backend process
    environment (INDICDEEPGUARD_ADMIN_TOKEN). Unset -> 503, never open.
    """
    token = os.environ.get("INDICDEEPGUARD_ADMIN_TOKEN", "")
    if not token:
        raise _error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "admin_not_configured",
            "No operator admin token is configured on the backend "
            "(INDICDEEPGUARD_ADMIN_TOKEN). Administrative operations are disabled.",
        )
    supplied = ""
    if authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not supplied or not secrets.compare_digest(supplied, token):
        raise _error(
            status.HTTP_401_UNAUTHORIZED,
            "unauthorized_admin",
            "A valid operator bearer token is required for this operation.",
        )


def _persistence_error() -> HTTPException:
    return _error(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "persistence_unavailable",
        "Investigation history storage is unavailable or corrupt.",
    )


@router.get("/investigations")
async def list_history(
    limit: int = Query(50, ge=1, le=200),
    include_deleted: bool = Query(False),
) -> Dict[str, Any]:
    try:
        return {
            "investigations": list_investigations(
                limit=limit, include_deleted=include_deleted
            )
        }
    except Exception as exc:
        raise _persistence_error() from exc


@router.get("/investigations/{investigation_id}")
async def get_history_record(investigation_id: str) -> Dict[str, Any]:
    try:
        record = get_investigation(investigation_id)
    except Exception as exc:
        raise _persistence_error() from exc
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
    except Exception as exc:
        raise _persistence_error() from exc
    if record.pop("duplicate", False):
        return JSONResponse(status_code=status.HTTP_200_OK, content=record)
    return record


@router.get("/research/contributions")
async def list_contributions(
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    try:
        return {"contributions": list_research_contributions(limit=limit)}
    except Exception as exc:
        raise _persistence_error() from exc


@router.post("/investigations/{investigation_id}/retention")
async def retention_action(
    investigation_id: str,
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _require_operator(authorization)
    try:
        payload = await request.json()
    except Exception as exc:
        raise _error(
            status.HTTP_400_BAD_REQUEST, "invalid_retention", "Request body must be JSON."
        ) from exc
    if not isinstance(payload, dict):
        raise _error(
            status.HTTP_400_BAD_REQUEST, "invalid_retention", "Request body must be a JSON object."
        )
    try:
        return set_investigation_retention(
            investigation_id,
            str(payload.get("action") or ""),
            str(payload.get("reason") or "") or None,
        )
    except LookupError as exc:
        raise _error(
            status.HTTP_404_NOT_FOUND, "investigation_not_found", "No persisted investigation has that identifier."
        ) from exc
    except ConflictError as exc:
        raise _error(status.HTTP_409_CONFLICT, "retention_conflict", str(exc)) from exc
    except ValueError as exc:
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_retention", str(exc)) from exc
    except Exception as exc:
        raise _persistence_error() from exc


@router.post("/research/contributions/{contribution_id}/review")
async def review(
    contribution_id: str,
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _require_operator(authorization)
    try:
        payload = await request.json()
    except Exception as exc:
        raise _error(
            status.HTTP_400_BAD_REQUEST, "invalid_review", "Request body must be JSON."
        ) from exc
    if not isinstance(payload, dict):
        raise _error(
            status.HTTP_400_BAD_REQUEST, "invalid_review", "Request body must be a JSON object."
        )
    try:
        return review_contribution(
            contribution_id,
            decision=str(payload.get("decision") or ""),
            reviewer=str(payload.get("reviewer") or ""),
            reason=str(payload.get("reason") or "") or None,
            provenance_ref=str(payload.get("provenance_ref") or "") or None,
            licence_evidence_ref=str(payload.get("licence_evidence_ref") or "") or None,
        )
    except LookupError as exc:
        raise _error(
            status.HTTP_404_NOT_FOUND, "contribution_not_found", "No research contribution has that identifier."
        ) from exc
    except ConflictError as exc:
        raise _error(status.HTTP_409_CONFLICT, "review_conflict", str(exc)) from exc
    except ValueError as exc:
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_review", str(exc)) from exc
    except Exception as exc:
        raise _persistence_error() from exc


@router.get("/audit-events")
async def audit_events(
    limit: int = Query(50, ge=1, le=200),
    entity_type: Optional[str] = Query(default=None),
    entity_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    try:
        return {
            "events": list_audit_events(
                limit=limit, entity_type=entity_type, entity_id=entity_id
            )
        }
    except Exception as exc:
        raise _persistence_error() from exc


@router.get("/research/readiness")
async def readiness() -> Dict[str, Any]:
    """Single fail-closed readiness report. Read-only; authorizes nothing."""
    from backend.dataset_readiness import build_readiness
    from backend.persistence import (
        list_evidence_records,
        list_experiment_authorizations,
    )
    from data_engineering.readiness import training_readiness_report

    persistence_error = False
    try:
        contributions = list_research_contributions(limit=200)
        counts: Dict[str, int] = {}
        for item in contributions:
            counts[item.get("status") or "UNKNOWN"] = counts.get(item.get("status") or "UNKNOWN", 0) + 1
        verified_licence = sum(
            1
            for record in list_evidence_records(limit=200)
            if record.get("evidence_type") == "LICENCE"
            and record.get("verification_status") == "VERIFIED"
            and {"research", "training"} <= set(record.get("permitted_uses") or [])
        )
        authorizations = list_experiment_authorizations(limit=50)
    except Exception:
        persistence_error = True
        contributions, counts, verified_licence, authorizations = [], {}, 0, []

    engine = build_readiness(
        contribution_counts=counts,
        verified_licence_evidence=verified_licence,
        authorizations=authorizations,
        persistence_error=persistence_error,
    )
    try:
        phase2 = training_readiness_report()
    except Exception:
        phase2 = {"components": {}, "blocker_details": ["readiness computation failed"], "checkpoint_integrity_snapshot": {}}
    # Checkpoint validation is reported from Phase-2 integrity, never as trained/validated.
    gates = engine["gates"] + [
        {
            "id": "checkpoint_validation",
            "status": "BLOCKED",
            "detail": "Local checkpoint integrity is reported below; trained/validated research claims remain false.",
            "verification_method": "data_engineering.readiness checkpoint hash snapshot",
            "evidence_refs": [],
            "failure_reason": "No independently validated checkpoint",
            "checked_at": engine["checked_at"],
            "dataset_version": "registry 2.0",
        }
    ]
    return {
        "ready": all(item["status"] == "READY" for item in gates),
        "gates": gates,
        "contributions": {"total": len(contributions), "by_status": counts},
        "phase2_training_readiness": {
            "real_dataset_training": phase2.get("real_dataset_training"),
            "components": phase2.get("components"),
            "blocker_details": phase2.get("blocker_details"),
            "checkpoint_integrity_snapshot": phase2.get("checkpoint_integrity_snapshot"),
        },
        "note": (
            "Readiness is evidence-backed and fail-closed. Even a READY gate set would "
            "still require explicit experiment authorization before any training or evaluation run."
        ),
    }


@router.post("/evidence-records", status_code=status.HTTP_201_CREATED)
async def register_evidence(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _require_operator(authorization)
    try:
        payload = await request.json()
    except Exception as exc:
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_evidence", "Request body must be JSON.") from exc
    if not isinstance(payload, dict):
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_evidence", "Request body must be a JSON object.")
    from backend.persistence import register_evidence_record

    try:
        return register_evidence_record(
            evidence_type=str(payload.get("evidence_type") or ""),
            issuer=str(payload.get("issuer") or ""),
            title=str(payload.get("title") or ""),
            content_sha256=str(payload.get("content_sha256") or ""),
            source_ref=str(payload.get("source_ref") or "") or None,
            issued_at=str(payload.get("issued_at") or "") or None,
            expires_at=str(payload.get("expires_at") or "") or None,
            permitted_uses=[str(u) for u in (payload.get("permitted_uses") or [])],
            restrictions=str(payload.get("restrictions") or "") or None,
            dataset_id=str(payload.get("dataset_id") or "") or None,
            local_path=str(payload.get("local_path") or "") or None,
        )
    except ValueError as exc:
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_evidence", str(exc)) from exc
    except Exception as exc:
        raise _persistence_error() from exc


@router.get("/evidence-records")
async def evidence_records(limit: int = Query(50, ge=1, le=200)) -> Dict[str, Any]:
    from backend.persistence import list_evidence_records

    try:
        return {"evidence_records": list_evidence_records(limit=limit)}
    except Exception as exc:
        raise _persistence_error() from exc


@router.post("/experiments/authorize", status_code=status.HTTP_201_CREATED)
async def authorize_experiment(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    _require_operator(authorization)
    try:
        payload = await request.json()
    except Exception as exc:
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_authorization", "Request body must be JSON.") from exc
    if not isinstance(payload, dict):
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_authorization", "Request body must be a JSON object.")
    from backend.persistence import create_experiment_authorization

    try:
        return create_experiment_authorization(
            dataset_id=str(payload.get("dataset_id") or ""),
            dataset_version=str(payload.get("dataset_version") or ""),
            task=str(payload.get("task") or ""),
            modalities=[str(m) for m in (payload.get("modalities") or [])],
            permitted_uses=[str(u) for u in (payload.get("permitted_uses") or [])],
            split_manifest_hash=str(payload.get("split_manifest_hash") or ""),
            annotation_version=str(payload.get("annotation_version") or "") or None,
            architecture=str(payload.get("architecture") or "") or None,
            protocol_ref=str(payload.get("protocol_ref") or "") or None,
            checkpoint_init=str(payload.get("checkpoint_init") or "") or None,
            approver=str(payload.get("approver") or ""),
            restrictions=str(payload.get("restrictions") or "") or None,
        )
    except ValueError as exc:
        raise _error(status.HTTP_400_BAD_REQUEST, "invalid_authorization", str(exc)) from exc
    except Exception as exc:
        raise _persistence_error() from exc


@router.get("/experiments/authorizations")
async def experiment_authorizations(limit: int = Query(50, ge=1, le=200)) -> Dict[str, Any]:
    from backend.persistence import list_experiment_authorizations

    try:
        return {"authorizations": list_experiment_authorizations(limit=limit)}
    except Exception as exc:
        raise _persistence_error() from exc


__all__ = ["router"]
