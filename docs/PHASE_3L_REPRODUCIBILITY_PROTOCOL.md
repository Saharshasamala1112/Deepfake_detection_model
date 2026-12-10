# Phase 3L — Reproducibility Protocol

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/reproducibility/reproducibility.py`

## 1. Purpose

Decide whether an experiment's declared evidence is sufficient to call it reproducible. A schema-valid provenance JSON is never sufficient by itself.

## 2. Inputs

`audit_reproducibility(manifest, *, checkpoint_audits=(), dataset_readiness=None, split_evidence=None, annotation_status=None, software_fingerprint=None, current_git_commit=None)`

The manifest is a `ExperimentProvenanceManifest` (or a mapping, which is validated first). Every additional input is optional and its absence is reported as `UNKNOWN`, never assumed clean.

## 3. Checks

| Check | PASS condition | FAIL condition |
|---|---|---|
| `manifest_schema` | Manifest parses | Mapping is invalid → `SCHEMA_INVALID` |
| `dataset_evidence` | Every dataset is `READY` | Any dataset is not READY → `DATASET_BLOCKED` |
| `split_evidence` | Status in PASS/PASSED/READY/CLEAN/COMPLETED | Anything else → `SPLIT_BLOCKED` |
| `annotation_approval` | Approved | Rejected/pending → finding; unknown stays UNKNOWN |
| `checkpoint_identity` | An audited checkpoint matches the manifest SHA-256 | No match or protected mismatch → `ARTIFACT_MISMATCH` |
| `calibration_compatibility` | `COMPATIBLE` or `NOT_APPLICABLE` | `INCOMPATIBLE` → `ARTIFACT_MISMATCH` |
| `software_provenance` | Dependency fingerprint matches | Mismatch → `INCOMPLETE_PROVENANCE` |
| `git_provenance` | Recorded commit equals the current commit | Mismatch → `INCOMPLETE_PROVENANCE` |
| `working_tree_state` | Clean | Dirty → warning only (`REPRODUCIBLE_WITH_WARNINGS`) |

## 4. Status Precedence

The statuses are decided in this documented order:

1. `SCHEMA_INVALID` — the manifest mapping does not validate.
2. `DATASET_BLOCKED` — dataset readiness failed.
3. `SPLIT_BLOCKED` — split evidence failed.
4. `ARTIFACT_MISMATCH` — checkpoint or calibration identity failed.
5. `CHECKPOINT_UNVERIFIED` — no checkpoint audit evidence exists.
6. `INCOMPLETE_PROVENANCE` — any other evidence is missing or mismatched.
7. `REPRODUCIBLE_WITH_WARNINGS` — all checks pass but the tree was dirty or a warning exists.
8. `REPRODUCIBLE` — every check passes, the working tree is clean and the commit matches.

A manifest alone therefore yields `CHECKPOINT_UNVERIFIED`, never `REPRODUCIBLE`.

## 5. Non-Goals

- The auditor never runs training or evaluation.
- It never authenticates evidence documents.
- It never modifies datasets or checkpoints.
- It does not establish accuracy, generalization or research authorization.

## 6. Report

`ReproducibilityReport` (schema `indicdeepguard_reproducibility_audit_v1`) records the experiment ID, status, per-check statuses, findings, warnings and claim boundary. It is JSON-serializable and deterministic.

## 7. Limitations

- Declared opaque tokens must be correct for the audit to be meaningful.
- Working-tree state and Git commit are caller-supplied.
- A passing audit is a software reproducibility check, not a scientific validation.
