# Phase 3L — Release Readiness Protocol

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/reproducibility/release.py`

## 1. Purpose

Keep three release levels strictly separate so that a working software package is never confused with an authorized research artifact or a production detector.

## 2. Release Levels

### Software release
| Item | Current evidence |
|---|---|
| `tests_pass` | Full pytest suite passes |
| `api_security_defaults_verified` | Video API disabled by default, bearer-token gated (Phase 3H.5) |
| `experimental_outputs_marked` | Video responses are experimental, never a verdict |
| `dependencies_and_configuration_documented` | `requirements.txt`, `core/config.py`, phase docs |
| `known_software_limitations_disclosed` | Each phase document has a limitations section |

### Research artifact release
| Item | Current status |
|---|---|
| `dataset_authorization_verified` | BLOCKED (Phase 3J) |
| `dataset_provenance_and_integrity_verified` | BLOCKED |
| `annotations_approved` | BLOCKED |
| `leakage_safe_split_approved` | BLOCKED |
| `checkpoint_provenance_established` | BLOCKED |
| `evaluation_and_calibration_completed` | BLOCKED |
| `reproducibility_audit_passed` | BLOCKED |
| `responsible_research_approval_recorded` | BLOCKED |

### Production release
| Item | Current status |
|---|---|
| `real_authentication_authorization_approved` | BLOCKED |
| `model_independently_validated` | BLOCKED |
| `security_review_completed` | BLOCKED |
| `operational_monitoring_and_limits_reviewed` | BLOCKED |
| `deployment_and_rollback_documented` | BLOCKED |
| `api_output_semantics_approved` | BLOCKED |

## 3. Current Result

| Level | Status |
|---|---|
| SOFTWARE_RELEASE | READY |
| RESEARCH_ARTIFACT_RELEASE | BLOCKED |
| PRODUCTION_RELEASE | BLOCKED |

`READY` records checklist satisfaction only. It does not authorize a release, and the software level being READY says nothing about research or production readiness.

## 4. Evidence Rules

Each item accepts `True` (PASSED), `False` (BLOCKED), `None`/absent (UNKNOWN) or a `(boolean, evidence_note)` pair. A level is `READY` only when **every** item is `PASSED`; `UNKNOWN` blocks. Unknown evidence keys are rejected.

## 5. CLI

`python -m data_engineering.cli research-release-readiness [--evidence FILE]`

Prints the report; exit code 0 only when the research artifact level is READY (currently 2). `--evidence` can supply explicit level evidence for a future authorized assessment.

## 6. Limitations

- Evidence is caller-declared; the tool does not authenticate it.
- Production readiness requires decisions outside this repository (auth architecture, deployment, monitoring).
- Research readiness remains blocked by the Phase 3J finding: no authorized dataset.
