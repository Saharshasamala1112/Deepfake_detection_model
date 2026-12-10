# Phase 3L — Audit Trail Specification

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/reproducibility/audit_trail.py`

## 1. Purpose

Provide an append-only, tamper-evident record of experiment lifecycle events for future authorized research. The chain detects modification, deletion, duplication and reordering relative to a trusted root.

## 2. Event Schema

`indicdeepguard_audit_event_v1`, version `1.0`:

| Field | Meaning |
|---|---|
| `sequence` | Zero-based position |
| `event_type` | Closed vocabulary |
| `timestamp_utc` | ISO-8601 with UTC offset |
| `payload` | Opaque references only (JSON primitives) |
| `previous_event_sha256` | Previous event hash, or the genesis hash |
| `event_sha256` | Hash of the canonical event content |
| `schema`, `schema_version` | Explicit versioning |

Event types: `DATASET_INTAKE_APPROVED`, `ANNOTATION_PACKAGE_APPROVED`, `SPLIT_MANIFEST_GENERATED`, `EXPERIMENT_CONFIGURATION_FROZEN`, `CHECKPOINT_REGISTERED`, `CALIBRATION_ARTIFACT_REGISTERED`, `EVALUATION_COMPLETED`, `RESEARCH_CLAIM_APPROVED`, `RELEASE_ARTIFACT_GENERATED`.

## 3. Canonical Serialization and Chaining

- Canonical JSON: sorted keys, compact separators, UTF-8, `allow_nan=False`.
- `event_sha256 = SHA-256(canonical content)`, where content excludes the recorded hash.
- The first event references the genesis value `"0" * 64`.
- `append_audit_event` refuses to append to an invalid chain and returns a new tuple (the input is unchanged).

## 4. Payload Safety

- Keys must match the opaque identifier convention.
- Keys resembling secrets or personal identifiers (`secret`, `token`, `password`, `credential`, `api_key`, `bearer`, `email`, `phone`, `aadhaar`, `passport`, `address`, `full_name`) are rejected.
- Values are strings (≤512 chars), numbers, booleans or null; no nested structures.

## 5. Verification

`verify_audit_chain(events, trusted_root=None)` returns a report with `status` (`VALID`, `TAMPERED`, `EMPTY`), `valid`, `event_count`, `errors`, `trusted_root_checked` and the chain head hash. It detects:

| Attack | Detection |
|---|---|
| Modified payload | Recorded hash no longer matches recomputed content |
| Deleted event | Sequence gap and broken previous-hash linkage |
| Duplicated event | Duplicate sequence number and duplicate event hash |
| Reordered events | Sequence mismatch and broken linkage |
| Forked/replaced chain | Trusted-root mismatch (when a root is supplied) |

An empty chain is reported as `EMPTY` and is not treated as valid.

## 6. Storage

- `write_audit_chain` writes sorted JSON and refuses to overwrite unless explicitly allowed.
- `load_audit_chain` refuses to return a chain that fails verification or whose declared head hash mismatches.
- `inspect_audit_chain` returns the verification report even for a tampered chain (used by the CLI).

## 7. Security Limitation (Explicit)

A hash chain cannot protect against an attacker who can rewrite the entire log **and** its trusted root. The root must be anchored in an external, trusted location (signed release, independent registry or organizational record). The mechanism also does not authenticate the truth of recorded events.

## 8. CLI

`python -m data_engineering.cli audit-chain-verify --chain FILE [--trusted-root HEX]`

Exit code 0 for a valid chain, 2 otherwise. Output JSON, no-overwrite.

## 9. Limitations

- No signature or key management is implemented; integrity depends on the trusted root.
- Event payloads are opaque strings; the chain records claims, not their evidence.
- No real experiment events exist in this checkout.
