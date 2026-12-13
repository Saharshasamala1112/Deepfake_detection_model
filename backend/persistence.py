"""Local investigation history and research-consent persistence.

This module is deliberately small and dependency-free (stdlib ``sqlite3``).

Boundaries that must not drift:

* Uploaded media bytes are **never** copied into the database. An analysis
  upload is for inference only; storing media would require an explicit
  retention policy that does not exist in this checkout.
* Research contributions are recorded as metadata only, always start as
  ``PENDING_REVIEW`` and are never training/evaluation eligible until the
  dataset governance gates pass and a human promotion step records it.
* Absolute local filesystem paths are stripped from stored results.
* Persistence failures must never fail an analysis request.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

LOG = logging.getLogger(__name__)

_LOCK = threading.Lock()
_PATH_KEY = re.compile(r"(^|_)(path|dir|directory)$", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def persistence_enabled() -> bool:
    value = os.environ.get("INDICDEEPGUARD_PERSISTENCE_ENABLED")
    if value is None:
        return True
    return value.strip().lower() in {"1", "true", "yes", "on"}


def db_path() -> Path:
    configured = os.environ.get("INDICDEEPGUARD_DB_PATH")
    if configured and configured.strip():
        return Path(configured).expanduser()
    # Follow the existing settings output directory so test isolation via
    # INDICDEEPGUARD_OUTPUT_DIR keeps the database out of the repository.
    from core.config import get_settings

    return Path(get_settings().output_dir) / "indicdeepguard.db"


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30)
    try:
        path.chmod(0o600)
    except OSError:
        pass
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=30000")
    return connection


def _strip_local_paths(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for key, item in value.items():
            if _PATH_KEY.search(str(key)):
                cleaned[key] = "[local path withheld]"
            elif str(key).lower() in {"checkpoint"} and isinstance(item, str):
                cleaned[key] = Path(item).name
            else:
                cleaned[key] = _strip_local_paths(item)
        return cleaned
    if isinstance(value, list):
        return [_strip_local_paths(item) for item in value]
    return value


def _first_text(*values: Any) -> Optional[str]:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
    return None


def record_analysis(
    *,
    kind: str,
    result: Dict[str, Any],
    filename: Optional[str] = None,
    media_sha256: Optional[str] = None,
) -> Optional[str]:
    """Persist one completed analysis. Returns the record id or ``None``.

    Any failure is logged and swallowed: history is auxiliary evidence, never
    a reason to fail inference.
    """
    if not persistence_enabled():
        return None
    try:
        forensics = result.get("forensics") or {}
        metadata = forensics.get("input_metadata") or {}
        identity = forensics.get("model_identity") or {}
        investigation_id = "INV-" + uuid.uuid4().hex[:16]
        record = {
            "id": investigation_id,
            "kind": kind,
            "status": str(result.get("status") or "unknown"),
            "created_at": _utc_now(),
            "filename": _first_text(
                filename,
                result.get("filename"),
                metadata.get("source_reference"),
            ),
            "media_sha256": _first_text(
                media_sha256,
                metadata.get("sha256"),
                (result.get("video") or {}).get("source_sha256"),
            ),
            "model_id": _first_text(
                identity.get("model_id"), result.get("model"), result.get("analysis_mode")
            ),
            "checkpoint_name": _first_text(
                identity.get("checkpoint"),
                Path(result["checkpoint"]).name if isinstance(result.get("checkpoint"), str) else None,
            ),
            "prediction": result.get("prediction") if isinstance(result.get("prediction"), str) else None,
            "score": result.get("fake_probability")
            if isinstance(result.get("fake_probability"), (int, float))
            else None,
            "error_type": result.get("error_type") if isinstance(result.get("error_type"), str) else None,
            "result_json": json.dumps(_strip_local_paths(result), default=str),
        }
        with _LOCK, closing(_connect()) as connection:
            init_db_on(connection)
            connection.execute(
                """
                INSERT INTO investigations (
                    id, kind, status, created_at, filename, media_sha256,
                    model_id, checkpoint_name, prediction, score,
                    error_type, result_json
                ) VALUES (
                    :id, :kind, :status, :created_at, :filename, :media_sha256,
                    :model_id, :checkpoint_name, :prediction, :score,
                    :error_type, :result_json
                )
                """,
                record,
            )
            connection.commit()
        return investigation_id
    except Exception:  # pragma: no cover - defensive: history must not break inference
        LOG.warning("Investigation persistence failed; analysis result unaffected", exc_info=True)
        return None


class ConflictError(Exception):
    """Raised when a lifecycle transition conflicts with current state."""


def _ensure_columns(
    connection: sqlite3.Connection, table: str, columns: Dict[str, str]
) -> None:
    existing = {
        row[1]
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for name, definition in columns.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def init_db_on(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS investigations (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            filename TEXT,
            media_sha256 TEXT,
            model_id TEXT,
            checkpoint_name TEXT,
            prediction TEXT,
            score REAL,
            error_type TEXT,
            result_json TEXT NOT NULL,
            retention_state TEXT NOT NULL DEFAULT 'ACTIVE',
            deleted_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_investigations_created
            ON investigations(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_investigations_sha
            ON investigations(media_sha256);

        CREATE TABLE IF NOT EXISTS research_contributions (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            filename TEXT NOT NULL,
            media_sha256 TEXT NOT NULL,
            licence TEXT NOT NULL,
            consent_scope TEXT NOT NULL,
            label_source TEXT NOT NULL,
            status TEXT NOT NULL,
            training_eligible INTEGER NOT NULL DEFAULT 0,
            evaluation_eligible INTEGER NOT NULL DEFAULT 0,
            notes TEXT,
            reviewed_by TEXT,
            reviewed_at TEXT,
            review_reason TEXT,
            provenance_ref TEXT,
            licence_evidence_ref TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_contributions_sha
            ON research_contributions(media_sha256);

        CREATE TABLE IF NOT EXISTS audit_events (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            from_state TEXT,
            to_state TEXT,
            reason TEXT,
            details_json TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_audit_entity
            ON audit_events(entity_type, entity_id, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_audit_created
            ON audit_events(created_at DESC);

        CREATE TABLE IF NOT EXISTS evidence_records (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            evidence_type TEXT NOT NULL,
            issuer TEXT NOT NULL,
            title TEXT NOT NULL,
            source_ref TEXT,
            content_sha256 TEXT NOT NULL,
            issued_at TEXT,
            expires_at TEXT,
            permitted_uses TEXT,
            restrictions TEXT,
            dataset_id TEXT,
            local_path TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_evidence_type
            ON evidence_records(evidence_type);

        CREATE TABLE IF NOT EXISTS experiment_authorizations (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            dataset_version TEXT NOT NULL,
            task TEXT NOT NULL,
            modalities_json TEXT NOT NULL,
            permitted_uses_json TEXT NOT NULL,
            split_manifest_hash TEXT NOT NULL,
            annotation_version TEXT,
            architecture TEXT,
            protocol_ref TEXT,
            checkpoint_init TEXT,
            approver TEXT NOT NULL,
            restrictions TEXT,
            status TEXT NOT NULL DEFAULT 'AUTHORIZED'
        );
        """
    )
    _ensure_columns(
        connection,
        "investigations",
        {
            "retention_state": "TEXT NOT NULL DEFAULT 'ACTIVE'",
            "deleted_at": "TEXT",
        },
    )
    _ensure_columns(
        connection,
        "research_contributions",
        {
            "reviewed_by": "TEXT",
            "reviewed_at": "TEXT",
            "review_reason": "TEXT",
            "provenance_ref": "TEXT",
            "licence_evidence_ref": "TEXT",
        },
    )


def _audit(
    connection: sqlite3.Connection,
    *,
    action: str,
    entity_type: str,
    entity_id: str,
    from_state: Optional[str],
    to_state: str,
    reason: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    connection.execute(
        """
        INSERT INTO audit_events (
            id, created_at, actor, action, entity_type, entity_id,
            from_state, to_state, reason, details_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "AUD-" + uuid.uuid4().hex[:16],
            _utc_now(),
            "operator",
            action,
            entity_type,
            entity_id,
            from_state,
            to_state,
            reason,
            json.dumps(details, default=str) if details else None,
        ),
    )


_SUMMARY_COLUMNS = (
    "id", "kind", "status", "created_at", "filename", "media_sha256",
    "model_id", "checkpoint_name", "prediction", "score", "error_type",
    "retention_state", "deleted_at",
)


def list_investigations(
    limit: int = 50, *, include_deleted: bool = False
) -> List[Dict[str, Any]]:
    if not persistence_enabled():
        return []
    safe_limit = max(1, min(int(limit), 200))
    where = "" if include_deleted else "WHERE retention_state != 'DELETED'"
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        rows = connection.execute(
            f"SELECT {', '.join(_SUMMARY_COLUMNS)} FROM investigations "
            f"{where} ORDER BY created_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_investigation(investigation_id: str) -> Optional[Dict[str, Any]]:
    if not persistence_enabled():
        return None
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        row = connection.execute(
            "SELECT * FROM investigations WHERE id = ?", (investigation_id,)
        ).fetchone()
    if row is None:
        return None
    record = dict(row)
    try:
        record["result"] = json.loads(record.pop("result_json"))
    except (ValueError, TypeError):
        record["result"] = None
        record.pop("result_json", None)
    return record


def validate_sha256(value: str) -> bool:
    return bool(_SHA256_RE.match((value or "").strip().lower()))


def media_sha256_of(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def create_research_contribution(
    *,
    filename: str,
    media_sha256: str,
    licence: str,
    consent_scope: str,
    label_source: str,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Record a consent-scoped research contribution (metadata only).

    The record always starts ``PENDING_REVIEW`` with both eligibility flags
    false. Promotion requires the dataset governance gates; nothing in this
    function can make a contribution training-eligible.
    """
    cleaned_sha = (media_sha256 or "").strip().lower()
    if not validate_sha256(cleaned_sha):
        raise ValueError("media_sha256 must be a 64-character lowercase hex SHA-256")
    for field_name, field_value in (
        ("filename", filename),
        ("licence", licence),
        ("consent_scope", consent_scope),
        ("label_source", label_source),
    ):
        if not (field_value or "").strip():
            raise ValueError(f"{field_name} is required")
    record = {
        "id": "CON-" + uuid.uuid4().hex[:16],
        "created_at": _utc_now(),
        "filename": Path(filename).name,
        "media_sha256": cleaned_sha,
        "licence": licence.strip(),
        "consent_scope": consent_scope.strip(),
        "label_source": label_source.strip(),
        "status": "PENDING_REVIEW",
        "training_eligible": 0,
        "evaluation_eligible": 0,
        "notes": (notes or "").strip() or None,
    }
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        existing = connection.execute(
            "SELECT * FROM research_contributions WHERE media_sha256 = ? "
            "ORDER BY created_at ASC LIMIT 1",
            (cleaned_sha,),
        ).fetchone()
        if existing is not None:
            duplicate = dict(existing)
            duplicate["training_eligible"] = bool(duplicate["training_eligible"])
            duplicate["evaluation_eligible"] = bool(duplicate["evaluation_eligible"])
            duplicate["duplicate"] = True
            return duplicate
        connection.execute(
            """
            INSERT INTO research_contributions (
                id, created_at, filename, media_sha256, licence,
                consent_scope, label_source, status, training_eligible,
                evaluation_eligible, notes
            ) VALUES (
                :id, :created_at, :filename, :media_sha256, :licence,
                :consent_scope, :label_source, :status, :training_eligible,
                :evaluation_eligible, :notes
            )
            """,
            record,
        )
        connection.commit()
    return {**record, "training_eligible": False, "evaluation_eligible": False}


def list_research_contributions(limit: int = 50) -> List[Dict[str, Any]]:
    if not persistence_enabled():
        return []
    safe_limit = max(1, min(int(limit), 200))
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        rows = connection.execute(
            "SELECT * FROM research_contributions ORDER BY created_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    records = []
    for row in rows:
        item = dict(row)
        item["training_eligible"] = bool(item["training_eligible"])
        item["evaluation_eligible"] = bool(item["evaluation_eligible"])
        records.append(item)
    return records


# --- Retention lifecycle ---------------------------------------------------

_RETENTION_TRANSITIONS = {
    "archive": {"ACTIVE": "ARCHIVED"},
    "restore": {"ARCHIVED": "ACTIVE"},
    "delete": {"ACTIVE": "DELETED", "ARCHIVED": "DELETED"},
}


def set_investigation_retention(
    investigation_id: str, action: str, reason: Optional[str] = None
) -> Dict[str, Any]:
    """Archive/restore/delete one investigation record (soft delete).

    Deletion tombstones the stored result payload; the metadata row and the
    audit event remain. Media bytes were never stored, so this deletes
    history metadata/results only — it cannot delete an original upload.
    """
    action_key = (action or "").strip().lower()
    if action_key not in _RETENTION_TRANSITIONS:
        raise ValueError("action must be one of: archive, restore, delete")
    clean_reason = (reason or "").strip() or None
    if action_key == "delete" and not clean_reason:
        raise ValueError("A documented reason is required to delete an investigation record")
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        row = connection.execute(
            "SELECT * FROM investigations WHERE id = ?", (investigation_id,)
        ).fetchone()
        if row is None:
            raise LookupError("investigation_not_found")
        current = dict(row)
        from_state = current.get("retention_state") or "ACTIVE"
        targets = _RETENTION_TRANSITIONS[action_key]
        if from_state not in targets:
            raise ConflictError(
                f"Cannot {action_key} an investigation in state {from_state}"
            )
        to_state = targets[from_state]
        if to_state == "DELETED":
            connection.execute(
                "UPDATE investigations SET retention_state = 'DELETED', "
                "deleted_at = ?, result_json = 'null' WHERE id = ?",
                (_utc_now(), investigation_id),
            )
        else:
            connection.execute(
                "UPDATE investigations SET retention_state = ? WHERE id = ?",
                (to_state, investigation_id),
            )
        _audit(
            connection,
            action=f"investigation.{action_key}",
            entity_type="investigation",
            entity_id=investigation_id,
            from_state=from_state,
            to_state=to_state,
            reason=clean_reason,
            details={"media_sha256": current.get("media_sha256")},
        )
        connection.commit()
        updated = connection.execute(
            "SELECT * FROM investigations WHERE id = ?", (investigation_id,)
        ).fetchone()
    record = dict(updated)
    try:
        record["result"] = json.loads(record.pop("result_json"))
    except (ValueError, TypeError):
        record["result"] = None
        record.pop("result_json", None)
    return record


# --- Contribution review lifecycle ------------------------------------------

_REVIEW_TRANSITIONS = {
    "NEEDS_MORE_INFORMATION": {"PENDING_REVIEW", "SUSPENDED"},
    "APPROVED": {"PENDING_REVIEW", "NEEDS_MORE_INFORMATION"},
    "REJECTED": {"PENDING_REVIEW", "NEEDS_MORE_INFORMATION", "SUSPENDED"},
    "SUSPENDED": {"APPROVED"},
    "WITHDRAWN": {"PENDING_REVIEW", "NEEDS_MORE_INFORMATION", "SUSPENDED"},
}
_REVIEW_TERMINAL = {"REJECTED", "WITHDRAWN"}


def review_contribution(
    contribution_id: str,
    *,
    decision: str,
    reviewer: str,
    reason: Optional[str] = None,
    provenance_ref: Optional[str] = None,
    licence_evidence_ref: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply one audited reviewer decision. Eligibility always stays false:
    approval records governance review only — dataset/experiment gates elsewhere
    still decide any future training eligibility."""
    target = (decision or "").strip().upper()
    if target not in _REVIEW_TRANSITIONS:
        raise ValueError(
            "decision must be one of: " + ", ".join(sorted(_REVIEW_TRANSITIONS))
        )
    reviewer_clean = (reviewer or "").strip()
    if not reviewer_clean:
        raise ValueError("reviewer is required")
    reason_clean = (reason or "").strip() or None
    if target in {"REJECTED", "SUSPENDED"} and not reason_clean:
        raise ValueError(f"A documented reason is required to {target.lower()} a contribution")
    provenance_clean = (provenance_ref or "").strip() or None
    licence_clean = (licence_evidence_ref or "").strip() or None
    if target == "APPROVED" and (not provenance_clean or not licence_clean):
        raise ValueError(
            "Approval requires both provenance_ref and licence_evidence_ref evidence references"
        )
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        row = connection.execute(
            "SELECT * FROM research_contributions WHERE id = ?", (contribution_id,)
        ).fetchone()
        if row is None:
            raise LookupError("contribution_not_found")
        current = dict(row)
        from_state = current.get("status") or "PENDING_REVIEW"
        if target == "APPROVED":
            _verify_evidence_on(connection, provenance_clean, "PROVENANCE")
            licence_record = _verify_evidence_on(connection, licence_clean, "LICENCE")
            try:
                uses = set(json.loads(licence_record.get("permitted_uses") or "[]"))
            except (ValueError, TypeError):
                uses = set()
            if not {"research", "training"} <= uses:
                raise ValueError(
                    "Licence evidence does not permit both research and training use"
                )
        if from_state in _REVIEW_TERMINAL:
            raise ConflictError(f"Contribution is already {from_state} (terminal)")
        if from_state not in _REVIEW_TRANSITIONS[target]:
            raise ConflictError(f"Cannot move contribution from {from_state} to {target}")
        connection.execute(
            """
            UPDATE research_contributions
            SET status = ?, reviewed_by = ?, reviewed_at = ?,
                review_reason = ?, provenance_ref = COALESCE(?, provenance_ref),
                licence_evidence_ref = COALESCE(?, licence_evidence_ref),
                training_eligible = 0, evaluation_eligible = 0
            WHERE id = ?
            """,
            (
                target,
                reviewer_clean,
                _utc_now(),
                reason_clean,
                provenance_clean,
                licence_clean,
                contribution_id,
            ),
        )
        _audit(
            connection,
            action=f"contribution.{target.lower()}",
            entity_type="contribution",
            entity_id=contribution_id,
            from_state=from_state,
            to_state=target,
            reason=reason_clean,
            details={"reviewer": reviewer_clean},
        )
        connection.commit()
        updated = connection.execute(
            "SELECT * FROM research_contributions WHERE id = ?", (contribution_id,)
        ).fetchone()
    record = dict(updated)
    record["training_eligible"] = bool(record["training_eligible"])
    record["evaluation_eligible"] = bool(record["evaluation_eligible"])
    return record


# --- Evidence verification ---------------------------------------------------

EVIDENCE_TYPES = {"PROVENANCE", "LICENCE", "CONSENT", "AUTHORIZATION", "ANNOTATION", "OTHER"}
PERMITTED_USES = {
    "research",
    "training",
    "evaluation",
    "redistribution",
    "derivative_dataset",
    "publication",
    "commercial",
}


def evidence_dir() -> Path:
    configured = os.environ.get("INDICDEEPGUARD_EVIDENCE_DIR")
    if configured and configured.strip():
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[1] / "data_engineering" / "evidence"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_evidence_local(local_path: str) -> Path:
    candidate = Path(local_path)
    if candidate.is_absolute():
        raise ValueError("local_path must be relative to the controlled evidence directory")
    base = evidence_dir().resolve()
    resolved = (base / candidate).resolve()
    if base not in resolved.parents and resolved != base:
        raise ValueError("local_path escapes the controlled evidence directory")
    if not resolved.is_file():
        raise ValueError("local evidence file does not exist")
    return resolved


def _parse_expiry(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    text = value.strip()
    try:
        if len(text) == 10:
            return datetime.fromisoformat(text + "T23:59:59+00:00")
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _evidence_status(record: Dict[str, Any]) -> str:
    expires = _parse_expiry(record.get("expires_at"))
    if record.get("expires_at") and expires is None:
        return "INCOMPLETE"
    if expires is not None and expires < datetime.now(timezone.utc):
        return "EXPIRED"
    if record.get("evidence_type") == "LICENCE":
        try:
            uses = json.loads(record.get("permitted_uses") or "[]")
        except (ValueError, TypeError):
            uses = []
        if not uses:
            return "INCOMPLETE"
    if record.get("local_path"):
        try:
            actual = _sha256_file(_resolve_evidence_local(str(record["local_path"])))
        except (OSError, ValueError):
            return "HASH_MISMATCH"
        if actual != (record.get("content_sha256") or "").lower():
            return "HASH_MISMATCH"
    return "VERIFIED"


def register_evidence_record(
    *,
    evidence_type: str,
    issuer: str,
    title: str,
    content_sha256: str,
    source_ref: Optional[str] = None,
    issued_at: Optional[str] = None,
    expires_at: Optional[str] = None,
    permitted_uses: Optional[List[str]] = None,
    restrictions: Optional[str] = None,
    dataset_id: Optional[str] = None,
    local_path: Optional[str] = None,
) -> Dict[str, Any]:
    etype = (evidence_type or "").strip().upper()
    if etype not in EVIDENCE_TYPES:
        raise ValueError("evidence_type must be one of: " + ", ".join(sorted(EVIDENCE_TYPES)))
    if not (issuer or "").strip():
        raise ValueError("issuer is required")
    if not (title or "").strip():
        raise ValueError("title is required")
    cleaned_hash = (content_sha256 or "").strip().lower()
    if not validate_sha256(cleaned_hash):
        raise ValueError("content_sha256 must be a 64-character hex SHA-256")
    uses = [str(u).strip().lower() for u in (permitted_uses or [])]
    unknown = [u for u in uses if u not in PERMITTED_USES]
    if unknown:
        raise ValueError("Unknown permitted uses: " + ", ".join(sorted(set(unknown))))
    if etype == "LICENCE" and not uses:
        raise ValueError("Licence evidence requires at least one permitted use")
    clean_local = (local_path or "").strip() or None
    if clean_local:
        actual = _sha256_file(_resolve_evidence_local(clean_local))
        if actual != cleaned_hash:
            raise ValueError("content_sha256 does not match the local evidence file")
    record = {
        "id": "EVD-" + uuid.uuid4().hex[:16],
        "created_at": _utc_now(),
        "evidence_type": etype,
        "issuer": issuer.strip(),
        "title": title.strip(),
        "source_ref": (source_ref or "").strip() or None,
        "content_sha256": cleaned_hash,
        "issued_at": (issued_at or "").strip() or None,
        "expires_at": (expires_at or "").strip() or None,
        "permitted_uses": json.dumps(sorted(set(uses))),
        "restrictions": (restrictions or "").strip() or None,
        "dataset_id": (dataset_id or "").strip() or None,
        "local_path": clean_local,
    }
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        connection.execute(
            """
            INSERT INTO evidence_records (
                id, created_at, evidence_type, issuer, title, source_ref,
                content_sha256, issued_at, expires_at, permitted_uses,
                restrictions, dataset_id, local_path
            ) VALUES (
                :id, :created_at, :evidence_type, :issuer, :title, :source_ref,
                :content_sha256, :issued_at, :expires_at, :permitted_uses,
                :restrictions, :dataset_id, :local_path
            )
            """,
            record,
        )
        _audit(
            connection,
            action="evidence.registered",
            entity_type="evidence",
            entity_id=record["id"],
            from_state=None,
            to_state="VERIFIED" if not clean_local else _evidence_status(record),
            details={"evidence_type": etype},
        )
        connection.commit()
    return {**record, "permitted_uses": sorted(set(uses)), "verification_status": _evidence_status(record)}


def _verify_evidence_on(
    connection: sqlite3.Connection, ref: Optional[str], expected_type: str
) -> Dict[str, Any]:
    if not ref or not ref.strip():
        raise ValueError(f"A {expected_type} evidence reference is required for approval")
    row = connection.execute(
        "SELECT * FROM evidence_records WHERE id = ?", (ref.strip(),)
    ).fetchone()
    if row is None:
        raise ValueError(f"{expected_type} evidence reference does not resolve: {ref.strip()}")
    record = dict(row)
    if record.get("evidence_type") != expected_type:
        raise ValueError(
            f"Evidence {record['id']} is type {record.get('evidence_type')}, expected {expected_type}"
        )
    status = _evidence_status(record)
    if status != "VERIFIED":
        raise ValueError(f"{expected_type} evidence {record['id']} is not verified (status: {status})")
    return record


def list_evidence_records(limit: int = 50) -> List[Dict[str, Any]]:
    if not persistence_enabled():
        return []
    safe_limit = max(1, min(int(limit), 200))
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        rows = connection.execute(
            "SELECT * FROM evidence_records ORDER BY created_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    records = []
    for row in rows:
        record = dict(row)
        try:
            record["permitted_uses"] = json.loads(record.get("permitted_uses") or "[]")
        except (ValueError, TypeError):
            record["permitted_uses"] = []
        record["verification_status"] = _evidence_status(record)
        records.append(record)
    return records


def experiments_dir() -> Path:
    configured = os.environ.get("INDICDEEPGUARD_EXPERIMENTS_DIR")
    if configured and configured.strip():
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[1] / "experiments"


def find_split_manifest_by_hash(expected_hash: str) -> Optional[Path]:
    cleaned = (expected_hash or "").strip().lower()
    if not validate_sha256(cleaned):
        return None
    base = experiments_dir()
    if not base.is_dir():
        return None
    for candidate in sorted(base.rglob("*split*.json")):
        try:
            if _sha256_file(candidate) == cleaned:
                return candidate
        except OSError:
            continue
    return None


def create_experiment_authorization(
    *,
    dataset_id: str,
    dataset_version: str,
    task: str,
    modalities: List[str],
    permitted_uses: List[str],
    split_manifest_hash: str,
    annotation_version: Optional[str],
    architecture: Optional[str],
    protocol_ref: Optional[str],
    checkpoint_init: Optional[str],
    approver: str,
    restrictions: Optional[str] = None,
) -> Dict[str, Any]:
    """Record an explicit experiment authorization. Creates no run.

    Fail-closed: the split manifest hash must resolve to an actual split
    file under the experiments directory (whose loader also enforces group
    disjointness). A hash string alone authorizes nothing.
    """
    for field_name, value in (
        ("dataset_id", dataset_id),
        ("dataset_version", dataset_version),
        ("task", task),
        ("approver", approver),
    ):
        if not (value or "").strip():
            raise ValueError(f"{field_name} is required")
    split_path = find_split_manifest_by_hash(split_manifest_hash)
    if split_path is None:
        raise ValueError(
            "split_manifest_hash does not resolve to a split manifest under the experiments directory"
        )
    from core.experiments.splits import load_split_set

    load_split_set(split_path)  # raises on leakage/format problems: fail closed
    record = {
        "id": "EXPAUTH-" + uuid.uuid4().hex[:16],
        "created_at": _utc_now(),
        "dataset_id": dataset_id.strip(),
        "dataset_version": dataset_version.strip(),
        "task": task.strip(),
        "modalities_json": json.dumps([str(m) for m in (modalities or [])]),
        "permitted_uses_json": json.dumps([str(u) for u in (permitted_uses or [])]),
        "split_manifest_hash": split_manifest_hash.strip().lower(),
        "annotation_version": (annotation_version or "").strip() or None,
        "architecture": (architecture or "").strip() or None,
        "protocol_ref": (protocol_ref or "").strip() or None,
        "checkpoint_init": (checkpoint_init or "").strip() or None,
        "approver": approver.strip(),
        "restrictions": (restrictions or "").strip() or None,
        "status": "AUTHORIZED",
    }
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        connection.execute(
            """
            INSERT INTO experiment_authorizations (
                id, created_at, dataset_id, dataset_version, task,
                modalities_json, permitted_uses_json, split_manifest_hash,
                annotation_version, architecture, protocol_ref,
                checkpoint_init, approver, restrictions, status
            ) VALUES (
                :id, :created_at, :dataset_id, :dataset_version, :task,
                :modalities_json, :permitted_uses_json, :split_manifest_hash,
                :annotation_version, :architecture, :protocol_ref,
                :checkpoint_init, :approver, :restrictions, :status
            )
            """,
            record,
        )
        _audit(
            connection,
            action="experiment.authorized",
            entity_type="experiment_authorization",
            entity_id=record["id"],
            from_state=None,
            to_state="AUTHORIZED",
            details={"dataset_id": record["dataset_id"], "split_manifest_hash": record["split_manifest_hash"]},
        )
        connection.commit()
    return {
        **record,
        "modalities": json.loads(record["modalities_json"]),
        "permitted_uses": json.loads(record["permitted_uses_json"]),
    }


def list_experiment_authorizations(limit: int = 50) -> List[Dict[str, Any]]:
    if not persistence_enabled():
        return []
    safe_limit = max(1, min(int(limit), 200))
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        rows = connection.execute(
            "SELECT * FROM experiment_authorizations ORDER BY created_at DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    records = []
    for row in rows:
        record = dict(row)
        record["modalities"] = json.loads(record.pop("modalities_json") or "[]")
        record["permitted_uses"] = json.loads(record.pop("permitted_uses_json") or "[]")
        records.append(record)
    return records


def list_audit_events(
    *,
    limit: int = 50,
    entity_type: Optional[str] = None,
    entity_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not persistence_enabled():
        return []
    safe_limit = max(1, min(int(limit), 200))
    clauses = []
    params: List[Any] = []
    if entity_type:
        clauses.append("entity_type = ?")
        params.append(entity_type)
    if entity_id:
        clauses.append("entity_id = ?")
        params.append(entity_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        rows = connection.execute(
            f"SELECT * FROM audit_events {where} ORDER BY created_at DESC LIMIT ?",
            [*params, safe_limit],
        ).fetchall()
    events = []
    for row in rows:
        event = dict(row)
        try:
            event["details"] = json.loads(event.pop("details_json")) if event.get("details_json") else None
        except (ValueError, TypeError):
            event["details"] = None
            event.pop("details_json", None)
        events.append(event)
    return events
