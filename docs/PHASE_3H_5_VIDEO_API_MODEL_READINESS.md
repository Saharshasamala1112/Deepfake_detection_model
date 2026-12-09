# Phase 3H.5 — Video API Model Readiness

**Status:** IMPLEMENTED AND TESTED (readiness reporting only)  
**Date:** 2026-12-09

## 1. Purpose

Make model readiness explicit at the API boundary so that a working HTTP endpoint is never mistaken for a validated detector. The API reuses the Phase 3H.4 readiness records instead of inventing new states.

## 2. Distinct States (Never Collapsed)

| # | State | Where reported | Current value |
|---|---|---|---|
| 1 | Architecture available | `model_readiness[].architecture_available` | `true` (classes exist) |
| 2 | Model instantiated | `model_readiness[].instantiated` | `true` (module built) |
| 3 | Checkpoint loaded | `model_readiness[].checkpoint_loaded` | `false` by default |
| 4 | Model trained | `model_readiness[].trained_claim` | `false` (never claimed here) |
| 5 | Model independently validated | `model_readiness[].validated_claim` | `false` (never claimed here) |
| 6 | Dataset research eligible | Phase 3I readiness gates | `BLOCKED` |

`MODEL_READINESS_STATES` are `EXPERIMENTAL_UNTRAINED`, `LOCAL_CHECKPOINT_LOADED`, `TRAINED_UNVALIDATED`, `VALIDATED`. Only the first two can be produced by this checkout; the last two are never emitted because no training or independent evaluation exists.

## 3. API Capability Status

| Value | Meaning |
|---|---|
| `EXPERIMENTAL_UNTRAINED` | At least one executed model has no loaded checkpoint |
| `EXPERIMENTAL_LOCAL_CHECKPOINT_UNVALIDATED` | All executed models loaded explicit local checkpoints; none is trained or validated |
| `UNAVAILABLE` | The pipeline could not initialize models |

## 4. Verdict Gating

The response always sets:

- `verdict_available: false`
- `verdict_unavailable_reason`: the models are not trained and independently validated in this checkout.

There is no request parameter, header or configuration flag that enables a FAKE/REAL verdict, and none that bypasses the model-readiness state. Even with all local checkpoints loaded, the capability remains `EXPERIMENTAL_LOCAL_CHECKPOINT_UNVALIDATED` because a checkpoint is not proof of training or validation.

Clip-level raw logits and uncalibrated sigmoid scores are exposed for software diagnostics only, under names that distinguish them from confidence.

## 5. Checkpoint Lifecycle

- The HTTP request cannot supply a checkpoint path or URL.
- The service-level integration accepts explicit local checkpoint paths (used by tests and future server-side wiring) for roles `spatial_backbone`, `temporal_encoder` and `localization_head`.
- Loading is strict through the existing safe loaders; missing or incompatible files fail explicitly (`503 model_unavailable` at the API layer).
- No fallback to random weights occurs when a checkpoint is requested.
- URLs are treated as missing local paths; nothing is fetched.
- Checkpoints are read-only and never written or modified.
- Protected checkpoints (`best_model.pth`, `training/model.pth`) are never used in tests.

## 6. What a Verdict Would Require

1. A trained temporal and localization model with authorized training data.
2. Independent evaluation on a protected, leakage-safe split.
3. Calibration evidence for any reported score.
4. Authorized dataset access and annotation provenance (Phase 3I gates A-E, G-H).
5. An approved evidence path that does not modify canonical schemas.
6. An explicit product decision and authentication/authorization deployment.

None of these exists, so no verdict is produced.

## 7. Claim Boundary

A loaded checkpoint is not a trained model, a trained model is not a validated model, a validated model is not authorized for a dataset, and API access is not dataset authorization. Experimental output is not a research prediction.
