# Phase 3L — Experiment Provenance Specification

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/reproducibility/provenance.py`

## 1. Purpose

Define the additive, versioned manifest that traces one experiment to its datasets, annotations, split, model, checkpoint, preprocessing, evaluation, calibration, software and approvals. It does not modify any canonical schema.

Schema: `indicdeepguard_experiment_provenance_v1`, version `1.0`.

## 2. Structure

```
ExperimentProvenanceManifest
├── experiment_id, created_at_utc (UTC required)
├── research_protocol_id / research_protocol_version
├── datasets: DatasetProvenanceReference[]
│   ├── dataset_id
│   ├── registry_version
│   ├── integrity_manifest_reference
│   └── authorization_evidence_reference
├── annotations: AnnotationProvenanceReference[]
│   ├── annotation_package_id / annotation_package_version
│   └── approval_status (APPROVED | PENDING | REJECTED | UNKNOWN)
├── split_manifest_reference
├── group_isolation_evidence_reference
├── model_architecture_id, model_configuration
├── checkpoint_sha256
├── preprocessing_config_reference, preprocessing_version
├── training_config_reference
├── evaluation_protocol_reference
├── calibration_artifact_identity (optional)
├── random_seeds
├── software_version, dependency_fingerprint
├── git_commit (optional), working_tree_dirty (optional)
├── hardware_runtime (JSON-safe mapping)
├── operator_reference, approval_reference (opaque)
└── schema / schema_version
```

## 3. Missing Versus Unknown

The repository's existing sentinel convention is reused: `UNKNOWN`, `UNAVAILABLE` and `NOT_APPLICABLE`. Optional references default to `UNKNOWN`; they are never filled with guesses. A reference present as a value is a caller declaration, not authenticated evidence.

## 4. Validation Rules

- Opaque identifiers only (`^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$`), no secret-like material.
- `created_at_utc` must be ISO-8601 with a UTC offset (naive and non-UTC offsets are rejected).
- `checkpoint_sha256` must be 64 lowercase hex.
- `label`-style mappings are JSON-safe; NaN/Infinity are rejected.
- Dataset and annotation package IDs must be unique.
- `git_commit` is 7–40 lowercase hex or absent.
- **Contradictions are rejected:** claiming a clean working tree without a Git commit identifier; duplicate references; malformed hashes; non-UTC timestamps.
- Random seeds must be a non-empty list of non-negative integers.

## 5. Fingerprint

`fingerprint` is the SHA-256 of the canonical JSON serialization (`sort_keys`, compact separators), so any field change changes it. It identifies a manifest but is not a signature.

## 6. Explicit Non-Claims

- A dirty working tree is not a reproducible release.
- A file existing is not a trained checkpoint.
- A manifest being valid is not a reproducible experiment.
- Git commits and provenance are never invented.

## 7. CLI

`python -m data_engineering.cli provenance-validate --manifest FILE [--output FILE]`

Exit code 0 for a valid manifest, 2 otherwise. Output is JSON and never overwritten without `--force`.

## 8. Limitations

- Evidence references are opaque and unauthenticated.
- Hardware metadata is caller-supplied and may be unavailable.
- The manifest records intent; the reproducibility auditor decides whether the evidence is sufficient.
