# Phase 3L — Checkpoint Audit Protocol

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/reproducibility/checkpoints.py`

## 1. Purpose

Record read-only provenance for each checkpoint/artifact without ever deserializing it. The audit establishes file identity and hash integrity; it does not establish that a model is trained, accurate or safe.

## 2. Recorded Fields

| Field | Meaning |
|---|---|
| `artifact_id` | Relative identifier only; absolute paths are rejected |
| `sha256` | Hash of the file bytes |
| `file_size_bytes` | Size on disk |
| `architecture_id` | Caller-declared architecture, or None |
| `model_configuration_identity` | Caller-declared config identity, or None |
| `creation_metadata` | `UNAVAILABLE` unless the caller supplies it |
| `training_provenance_reference` | Caller-supplied reference or None |
| `integrity_status` | `HASH_VERIFIED`, `PROTECTED_HASH_MATCH` or `PROTECTED_HASH_MISMATCH` |
| `validation_status` | `NOT_ASSESSED`, `CALIBRATION_COMPATIBLE` or `CALIBRATION_INCOMPATIBLE` |
| `calibration_compatibility` | `NOT_APPLICABLE`, `COMPATIBLE`, `INCOMPATIBLE` or `UNVERIFIABLE` |
| `protected_artifact` | Whether the artifact is in the protected baseline set |
| `model_validity` | Always `NOT_ASSESSED` |
| `trained_status` | Always `NOT_INFERRED` |
| `deserialized` | Always `False` |

## 3. Safety Rules

- The checkpoint is opened in binary read mode and hashed in chunks.
- No `torch.load`, `pickle`, unzip or code execution occurs. The record refuses `deserialized=True`.
- The file is never written, renamed or deleted.
- Missing or non-file paths raise `CheckpointAuditError`.
- Only the basename or a path relative to `base_dir` appears in the audit; public reports never contain absolute paths.

## 4. Protected Checkpoint Baselines

| Artifact | SHA-256 |
|---|---|
| `best_model.pth` | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` |
| `training/model.pth` | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` |

A `PROTECTED_HASH_MISMATCH` means the file changed; it does not by itself prove maliciousness, and a match does not prove model quality.

## 5. Calibration Compatibility

The audit does not parse calibration artifacts from disk. If the caller supplies a validated Phase 3K `CalibrationArtifact`, the audit compares its `checkpoint_sha256` with the file hash:

- equal → `COMPATIBLE`;
- different → `INCOMPATIBLE`;
- absent → `NOT_APPLICABLE`;
- wrong type → `UNVERIFIABLE`.

An incompatible artifact blocks reproducibility (see `ARTIFACT_MISMATCH`).

## 6. Hash Integrity Versus Model Validity

| Question | Answerable here |
|---|---|
| Do the bytes match a recorded hash? | Yes |
| Is the file the expected architecture? | Only as caller-declared metadata |
| Was the model trained? | No — never inferred |
| Is it accurate or calibrated? | No — requires authorized evaluation |

## 7. CLI

`python -m data_engineering.cli checkpoint-audit --checkpoint FILE [--base-dir DIR] [--protected-sha256 HEX] [--output FILE]`

Exit code 0 unless a protected hash mismatches (2). Output JSON with no-overwrite safety.

## 8. Limitations

- No checkpoint metadata is inspected (deliberately).
- Hash matching detects change relative to a manifest, not authenticity.
- Protected baselines are repository constants, not external attestations.
