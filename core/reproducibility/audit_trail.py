"""Phase 3L append-only, tamper-evident audit trail.

Events are canonically serialized and chained with SHA-256: each event records
its sequence number, UTC timestamp, the previous event's hash and its own hash.
Verification detects modified, deleted, duplicated or reordered events.

Limitation: a hash chain cannot protect against an attacker who can rewrite the
entire log *and* its trusted root. The trusted root must be anchored elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .provenance import utc_timestamp

AUDIT_EVENT_SCHEMA = "indicdeepguard_audit_event_v1"
AUDIT_EVENT_SCHEMA_VERSION = "1.0"
AUDIT_CHAIN_SCHEMA = "indicdeepguard_audit_chain_v1"
AUDIT_CHAIN_SCHEMA_VERSION = "1.0"

GENESIS_PREVIOUS_HASH = "0" * 64

AUDIT_EVENT_TYPES = (
    "DATASET_INTAKE_APPROVED",
    "ANNOTATION_PACKAGE_APPROVED",
    "SPLIT_MANIFEST_GENERATED",
    "EXPERIMENT_CONFIGURATION_FROZEN",
    "CHECKPOINT_REGISTERED",
    "CALIBRATION_ARTIFACT_REGISTERED",
    "EVALUATION_COMPLETED",
    "RESEARCH_CLAIM_APPROVED",
    "RELEASE_ARTIFACT_GENERATED",
)

AUDIT_CLAIM_BOUNDARY = (
    "The audit chain is tamper-evident relative to a trusted root stored "
    "elsewhere. It cannot detect an attacker who rewrites the whole log and the "
    "root, and it records declared events without authenticating them."
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PAYLOAD_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_FORBIDDEN_PAYLOAD_KEY = re.compile(
    r"(secret|token|password|credential|api[_-]?key|bearer|email|phone|"
    r"aadhaar|passport|address|full[_-]?name)",
    re.IGNORECASE,
)


class AuditTrailError(ValueError):
    """Raised for invalid audit events or chain operations."""


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _validate_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise AuditTrailError("payload must be a mapping")
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not _PAYLOAD_KEY.match(key):
            raise AuditTrailError(
                f"payload key {key!r} must match the opaque identifier convention"
            )
        if _FORBIDDEN_PAYLOAD_KEY.search(key):
            raise AuditTrailError(
                f"payload key {key!r} looks like a secret or personal identifier"
            )
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise AuditTrailError(
                f"payload value for {key!r} must be a JSON primitive"
            )
        if isinstance(value, float) and not (value == value and abs(value) != float("inf")):
            raise AuditTrailError(f"payload value for {key!r} must be finite")
        if isinstance(value, str) and (not value or len(value) > 512):
            raise AuditTrailError(
                f"payload value for {key!r} must be a non-empty string of at most 512 characters"
            )
        result[key] = value
    return result


@dataclass(frozen=True)
class AuditEvent:
    """One chained audit event."""

    sequence: int
    event_type: str
    timestamp_utc: str
    payload: Mapping[str, Any]
    previous_event_sha256: str
    event_sha256: str = ""
    schema: str = AUDIT_EVENT_SCHEMA
    schema_version: str = AUDIT_EVENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema != AUDIT_EVENT_SCHEMA:
            raise AuditTrailError("unsupported audit event schema")
        if self.schema_version != AUDIT_EVENT_SCHEMA_VERSION:
            raise AuditTrailError("unsupported audit event schema version")
        if (
            isinstance(self.sequence, bool)
            or not isinstance(self.sequence, int)
            or self.sequence < 0
        ):
            raise AuditTrailError("sequence must be a non-negative integer")
        if self.event_type not in AUDIT_EVENT_TYPES:
            raise AuditTrailError(f"unknown audit event type: {self.event_type!r}")
        utc_timestamp(self.timestamp_utc, "timestamp_utc")
        object.__setattr__(self, "payload", _validate_payload(self.payload))
        if not isinstance(self.previous_event_sha256, str) or not _SHA256.match(
            self.previous_event_sha256
        ):
            raise AuditTrailError(
                "previous_event_sha256 must be 64 lowercase hex characters"
            )
        computed = self._compute_hash()
        if not self.event_sha256:
            object.__setattr__(self, "event_sha256", computed)
        elif not _SHA256.match(self.event_sha256):
            raise AuditTrailError("event_sha256 must be 64 lowercase hex characters")

    def _content(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "sequence": self.sequence,
            "event_type": self.event_type,
            "timestamp_utc": self.timestamp_utc,
            "payload": dict(self.payload),
            "previous_event_sha256": self.previous_event_sha256,
        }

    def _compute_hash(self) -> str:
        return hashlib.sha256(_canonical_json(self._content()).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {**self._content(), "event_sha256": self.event_sha256}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "AuditEvent":
        if not isinstance(values, Mapping):
            raise AuditTrailError("audit event must be a mapping")
        required = (
            "sequence",
            "event_type",
            "timestamp_utc",
            "payload",
            "previous_event_sha256",
            "event_sha256",
        )
        for field in required:
            if field not in values:
                raise AuditTrailError(f"audit event is missing {field}")
        return cls(
            sequence=values["sequence"],
            event_type=values["event_type"],
            timestamp_utc=values["timestamp_utc"],
            payload=values["payload"],
            previous_event_sha256=values["previous_event_sha256"],
            event_sha256=values["event_sha256"],
            schema=values.get("schema", AUDIT_EVENT_SCHEMA),
            schema_version=values.get("schema_version", AUDIT_EVENT_SCHEMA_VERSION),
        )


def append_audit_event(
    events: Sequence[AuditEvent],
    *,
    event_type: str,
    payload: Mapping[str, Any],
    timestamp_utc: str,
) -> tuple[AuditEvent, ...]:
    """Return a new chain with one appended event. The input chain is unchanged."""

    chain = tuple(events)
    for item in chain:
        if not isinstance(item, AuditEvent):
            raise AuditTrailError("events must contain AuditEvent instances")
    if chain:
        report = verify_audit_chain(chain)
        if not report["valid"]:
            raise AuditTrailError(
                "cannot append to an invalid chain: " + "; ".join(report["errors"][:5])
            )
    previous = chain[-1].event_sha256 if chain else GENESIS_PREVIOUS_HASH
    event = AuditEvent(
        sequence=len(chain),
        event_type=event_type,
        timestamp_utc=timestamp_utc,
        payload=dict(payload),
        previous_event_sha256=previous,
    )
    return chain + (event,)


def verify_audit_chain(
    events: Sequence[AuditEvent],
    *,
    trusted_root: Optional[str] = None,
) -> dict[str, Any]:
    """Verify sequence, linkage, hashes and optional trusted root."""

    if trusted_root is not None and (
        not isinstance(trusted_root, str) or not _SHA256.match(trusted_root)
    ):
        raise AuditTrailError("trusted_root must be 64 lowercase hex characters")
    chain = tuple(events)
    errors: list[str] = []
    if not chain:
        return {
            "schema": AUDIT_CHAIN_SCHEMA,
            "status": "EMPTY",
            "valid": False,
            "event_count": 0,
            "errors": ["empty audit chain cannot be verified"],
            "trusted_root_checked": trusted_root is not None,
            "trusted_root": trusted_root,
            "chain_head_sha256": None,
            "claim_boundary": AUDIT_CLAIM_BOUNDARY,
        }
    seen_sequences: set[int] = set()
    seen_hashes: set[str] = set()
    for index, event in enumerate(chain):
        if not isinstance(event, AuditEvent):
            raise AuditTrailError("events must contain AuditEvent instances")
        if event.sequence in seen_sequences:
            errors.append(f"duplicate sequence number {event.sequence}")
        seen_sequences.add(event.sequence)
        if event.sequence != index:
            errors.append(
                f"sequence {event.sequence} found at position {index} "
                "(missing, duplicated or reordered event)"
            )
        expected_previous = (
            chain[index - 1].event_sha256
            if index > 0
            else (trusted_root if trusted_root is not None else GENESIS_PREVIOUS_HASH)
        )
        if event.previous_event_sha256 != expected_previous:
            errors.append(
                f"broken previous-hash linkage at sequence {event.sequence}"
            )
        if event.event_sha256 in seen_hashes:
            errors.append(f"duplicate event hash at sequence {event.sequence}")
        seen_hashes.add(event.event_sha256)
        if event.event_sha256 != event._compute_hash():
            errors.append(
                f"recorded event hash does not match content at sequence {event.sequence} "
                "(event was modified)"
            )
    return {
        "schema": AUDIT_CHAIN_SCHEMA,
        "status": "VALID" if not errors else "TAMPERED",
        "valid": not errors,
        "event_count": len(chain),
        "errors": errors,
        "trusted_root_checked": trusted_root is not None,
        "trusted_root": trusted_root,
        "chain_head_sha256": chain[-1].event_sha256,
        "claim_boundary": AUDIT_CLAIM_BOUNDARY,
    }


def audit_chain_to_dict(events: Sequence[AuditEvent]) -> dict[str, Any]:
    chain = tuple(events)
    report = verify_audit_chain(chain)
    if not report["valid"]:
        raise AuditTrailError(
            "cannot serialize an invalid audit chain: "
            + "; ".join(report["errors"][:5])
        )
    return {
        "schema": AUDIT_CHAIN_SCHEMA,
        "schema_version": AUDIT_CHAIN_SCHEMA_VERSION,
        "event_count": len(chain),
        "chain_head_sha256": chain[-1].event_sha256,
        "events": [event.to_dict() for event in chain],
    }


def write_audit_chain(
    events: Sequence[AuditEvent], path: str | Path, *, overwrite: bool = False
) -> Path:
    """Write a verified chain without overwriting by default."""

    payload = audit_chain_to_dict(events)
    destination = Path(path).expanduser()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Audit chain already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination


def load_audit_chain(path: str | Path) -> tuple[AuditEvent, ...]:
    """Load a chain and refuse to return a tampered one."""

    source = Path(path).expanduser()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditTrailError(f"could not read audit chain {source}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise AuditTrailError("audit chain must be a JSON object")
    if payload.get("schema") != AUDIT_CHAIN_SCHEMA:
        raise AuditTrailError("unsupported audit chain schema")
    if payload.get("schema_version") != AUDIT_CHAIN_SCHEMA_VERSION:
        raise AuditTrailError("unsupported audit chain schema version")
    raw_events = payload.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise AuditTrailError("audit chain must contain events")
    events = tuple(AuditEvent.from_dict(item) for item in raw_events)
    report = verify_audit_chain(events)
    if not report["valid"]:
        raise AuditTrailError(
            "audit chain failed verification: " + "; ".join(report["errors"][:5])
        )
    if payload.get("chain_head_sha256") != events[-1].event_sha256:
        raise AuditTrailError("declared chain head does not match the final event")
    return events


def inspect_audit_chain(
    path: str | Path, *, trusted_root: Optional[str] = None
) -> dict[str, Any]:
    """Verify a chain file and return the report even when it is tampered."""

    source = Path(path).expanduser()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditTrailError(f"could not read audit chain {source}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise AuditTrailError("audit chain must be a JSON object")
    if payload.get("schema") != AUDIT_CHAIN_SCHEMA:
        raise AuditTrailError("unsupported audit chain schema")
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        raise AuditTrailError("audit chain must contain an events list")
    events = tuple(AuditEvent.from_dict(item) for item in raw_events)
    report = verify_audit_chain(events, trusted_root=trusted_root)
    declared = payload.get("chain_head_sha256")
    report["declared_chain_head_sha256"] = declared
    if events and declared is not None and declared != events[-1].event_sha256:
        errors = list(report["errors"])
        errors.append("declared chain head does not match the final event")
        report["errors"] = errors
        report["valid"] = False
        report["status"] = "TAMPERED"
    return report


__all__ = [
    "AUDIT_CHAIN_SCHEMA",
    "AUDIT_CHAIN_SCHEMA_VERSION",
    "AUDIT_CLAIM_BOUNDARY",
    "AUDIT_EVENT_SCHEMA",
    "AUDIT_EVENT_SCHEMA_VERSION",
    "AUDIT_EVENT_TYPES",
    "GENESIS_PREVIOUS_HASH",
    "AuditEvent",
    "AuditTrailError",
    "append_audit_event",
    "audit_chain_to_dict",
    "inspect_audit_chain",
    "load_audit_chain",
    "verify_audit_chain",
    "write_audit_chain",
]
