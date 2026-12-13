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
            result_json TEXT NOT NULL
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
            notes TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_contributions_sha
            ON research_contributions(media_sha256);
        """
    )


_SUMMARY_COLUMNS = (
    "id", "kind", "status", "created_at", "filename", "media_sha256",
    "model_id", "checkpoint_name", "prediction", "score", "error_type",
)


def list_investigations(limit: int = 50) -> List[Dict[str, Any]]:
    if not persistence_enabled():
        return []
    safe_limit = max(1, min(int(limit), 200))
    with _LOCK, closing(_connect()) as connection:
        init_db_on(connection)
        rows = connection.execute(
            f"SELECT {', '.join(_SUMMARY_COLUMNS)} FROM investigations "
            "ORDER BY created_at DESC LIMIT ?",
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
