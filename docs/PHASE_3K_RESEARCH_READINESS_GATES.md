# Phase 3K — Research Readiness Gates

**Status:** IMPLEMENTED AND TESTED (software gate only); current state DATA_BLOCKED  
**Date:** 2026-12-10  
**Module:** `core/evaluation/research_readiness.py`

## 1. Purpose

Prevent software activity from being reported as research progress. The gate maps evidence to an explicit claim status and refuses `RESEARCH_READY` until every prerequisite is documented.

## 2. Statuses and Precedence

The first unsatisfied prerequisite names the status; every blocker is still listed.

| Order | Status | Trigger |
|---|---|---|
| 1 | `SOFTWARE_TEST_ONLY` | Data origin is a synthetic fixture (always wins) |
| 2 | `DATA_BLOCKED` | No authorized real dataset, or licence/provenance/consent/authorization unverified |
| 3 | `ANNOTATION_BLOCKED` | Annotations are not valid, reviewed and approved |
| 4 | `SPLIT_BLOCKED` | No leakage-safe group-aware split |
| 5 | `EXPERIMENTAL_UNTRAINED` | Model is architecture-only |
| 6 | `LOCAL_CHECKPOINT_UNVALIDATED` | Local checkpoint loaded but not trained/validated |
| 7 | `EVALUATION_BLOCKED` | No checkpoint hash, non-reproducible config, or no responsible approval |
| 8 | `INDEPENDENT_VALIDATION_PENDING` | Independent evaluation not completed |
| 9 | `CALIBRATION_BLOCKED` | Calibration methodology unsatisfied where probabilities are claimed |
| 10 | `RESEARCH_READY` | All prerequisites documented |

## 3. Evidence Fields

`ResearchClaimEvidence` records:

- `data_origin`: `real_authorized`, `synthetic_fixture` or `none`;
- `authorized_dataset`, `governance_verified`;
- `annotations_approved`, `leakage_safe_split`;
- `model_readiness`: the Phase 3H.5 vocabulary (`EXPERIMENTAL_UNTRAINED`, `LOCAL_CHECKPOINT_LOADED`, `TRAINED_UNVALIDATED`, `VALIDATED`);
- `trained_checkpoint_sha256`;
- `reproducible_config`, `independent_evaluation`, `calibration_satisfied`, `responsible_approval`.

## 4. Enforcement Rules

- A synthetic fixture can never reach `RESEARCH_READY`, even with every boolean true.
- An untrained model cannot carry a trained checkpoint identity (inconsistent evidence raises).
- A checkpoint hash is required before evaluation readiness.
- `research_ready` is exactly `status == "RESEARCH_READY"`.
- Missing evidence is never converted into a pass.

## 5. Current Project State

`current_research_status()` evaluates the default (empty) evidence and returns **DATA_BLOCKED**. This matches Phase 3J, which found no locally available authorized dataset. No dataset, checkpoint or claim changed this state.

## 6. Evaluation Report Contract

`EvaluationReport` (schema `indicdeepguard_evaluation_report_v1`, version `1.0`) records the claim assessment, protocol fingerprint and named sections. Each section must declare one status:

- `COMPLETED` — evaluation ran and produced a result;
- `BLOCKED` — prerequisites failed;
- `NOT_RUN` — no evaluation was attempted;
- `UNAVAILABLE` — the metric cannot be produced from the available inputs;
- `UNDEFINED` — the metric is mathematically undefined for these data.

A generated report is not evidence that a check passed, and a missing value is never serialized as zero.

## 7. The Nine RESEARCH_READY Prerequisites

1. Authorized dataset available.
2. Licence, provenance, consent and authorization verified.
3. Annotations valid and approved.
4. Leakage-safe splits.
5. Trained checkpoint identified by SHA-256.
6. Reproducible experiment configuration.
7. Independent evaluation complete.
8. Calibration methodology satisfied where probabilities are claimed.
9. Responsible approval recorded.

## 8. Limitations

- The gate validates declared evidence; it cannot authenticate documents.
- `responsible_approval` is the final human step and has no automated proof.
- `RESEARCH_READY` would still not establish accuracy or generalization; it means prerequisites are recorded.
