# Phase 3H.5 — Experimental Video Forensic API Specification

**Status:** IMPLEMENTED AND TESTED (software API integration only)  
**Date:** 2026-12-09

## 1. Purpose

Expose the existing Phase 3H.4 video forensic pipeline through a controlled HTTP endpoint without presenting untrained model outputs as valid deepfake predictions. This is API engineering only: no training, no real-data inference and no research validation.

## 2. Architecture

```
HTTP request
  -> bearer-token gate (fail-closed, disabled by default)
  -> request-parameter validation (bounded by server limits)
  -> one-video-at-a-time slot
  -> upload validation (extension, MIME consistency, declared size)
  -> bounded streaming to a unique temporary file
  -> pipelines.video_forensic_pipeline.analyze_video
  -> explicit experimental response (no verdict)
  -> temporary-file cleanup in finally
```

HTTP concerns live in `backend/routes/video.py`; upload, temp-file, pipeline and serialization concerns live in `backend/services/video_inference_service.py`. No preprocessing, feature extraction, temporal modeling, localization, decoding or evidence generation is duplicated.

## 3. Route

`POST /analyze/video` (multipart/form-data), registered additively on the existing FastAPI app. `/health`, `/analyze` and `/artifacts` are unchanged.

### Query parameters

| Parameter | Default | Bounds |
|---|---|---|
| `max_frames` | `min(32, max_frames_per_pass)` | `1 .. max_frames_per_pass` |
| `sampling_strategy` | `uniform` | `uniform` or `every_n_frames` |
| `sampling_step` | `1` | `>= 1` |
| `start_frame` | `0` | `>= 0` |
| `clip_length` | `8` | `1 .. max_frames_per_pass` |
| `stride` | `8` | `1 .. max_frames_per_pass` |

No checkpoint path, URL or model identifier is accepted from the request. The server-side pipeline configuration is fixed for this phase.

### Header

`Authorization: Bearer <token>` where the token is an operator-configured server secret. The endpoint is disabled unless both the enable flag and token are configured.

## 4. Response Schema

`VideoAnalyzeResponse` (`backend/schemas/video.py`):

| Field | Meaning |
|---|---|
| `status` | `experimental`, `partial` or `blocked` |
| `request_id` | Generated opaque request identifier |
| `type` | Always `video` |
| `filename` | Neutralized basename only |
| `analysis_mode` | `experimental_video_forensics` |
| `capability_status` | `EXPERIMENTAL_UNTRAINED`, `EXPERIMENTAL_LOCAL_CHECKPOINT_UNVALIDATED` or `UNAVAILABLE` |
| `verdict_available` | Always `false` in this phase |
| `verdict_unavailable_reason` | Explicit explanation |
| `video` | Public metadata (no filesystem path) |
| `processing` | Validation status, sampling configuration, sampled frame count, clip count, decoder config, warnings |
| `model_readiness` | Per-role readiness records (Phase 3H.4 contract) |
| `clip_classification` | Clip ID, raw clip logit, uncalibrated score, status |
| `temporal_detail` | Versioned `indicdeepguard_video_temporal_detail_v1` per-clip frame indices, timestamps, masks, frame logits, segments, decoder config |
| `evidence` | Existing `EvidenceItem` serializations |
| `errors` | Sanitized structured errors |
| `warnings` | Explicit warnings, including experimental and no-authenticity-proof notes |
| `claim_boundary` | Fixed non-validation statement |

There is deliberately **no** `prediction`, `fake_probability` or `confidence` field. Untrained output is never a FAKE/REAL verdict.

## 5. Status Semantics

| HTTP | `error_type` | Condition |
|---|---|---|
| 200 | status `experimental` | All selected clips analyzed; no verdict |
| 200 | status `partial` | Some clips analyzed and some stage failed |
| 200 | status `blocked` | No clip analyzed because of model/inference failure |
| 400 | `invalid_upload`, `empty_upload`, `invalid_options` | Bad request data or parameters |
| 401 | `unauthorized` | Missing or invalid bearer token |
| 413 | `upload_too_large` | Declared or streamed size over the limit |
| 415 | `unsupported_format` | Extension outside the allowed video set |
| 422 | `corrupted_video`, `resource_limit` | Undecodable video or duration/dimension limit |
| 429 | `busy` | Another video analysis holds the single processing slot |
| 500 | `processing_error` | Unexpected pipeline or serialization failure |
| 503 | `video_api_disabled`, `video_api_token_not_configured`, `model_unavailable` | Service not configured or models could not initialize |

Error bodies use the existing envelope: `{"status": "error", "type": "api", "error_type": "...", "error": "..."}`. Internal exception text is never returned.

A `blocked` or `partial` response is never a successful verdict. A run with no suspicious segments does not establish authenticity.

## 6. Evidence Serialization

- Existing `EvidenceItem` objects only; `indicdeepguard_forensic_evidence_v1` is unchanged.
- The API-level `temporal_detail` is a separate, explicitly versioned structure because the canonical schema cannot represent every temporal field.
- `indicdeepguard_video_forensic_analysis_v1` is not modified.
- Evidence provenance is preserved; no score is emitted in the evidence item.
- Attention weights are never converted into evidence.

## 7. Frontend Compatibility

The React frontend was inspected and not changed. No API client consumes `/analyze/video`. A future UI integration must:
- label the output as experimental/untrained;
- never render uncalibrated scores as confidence percentages;
- never render missing results as REAL;
- never render attention as a manipulation explanation;
- explain when no verdict is available.

## 8. Resource Limits

| Limit | Source |
|---|---|
| Upload size | `min(video_api_max_upload_bytes, max_video_bytes)` |
| Video duration | `max_video_duration_seconds` |
| Frame dimensions | `min_frame_width`, `min_frame_height` |
| Sampled frames | `max_frames_per_pass` |
| Clip length/stride | `max_frames_per_pass` |
| Concurrency | One video analysis at a time (429 otherwise) |

No existing limit was increased.

## 9. Limitations

- Synchronous processing with no hard timeout; bounded by sampling and clip limits.
- No model cache: the default architecture is constructed per request.
- No persistent storage, queue, background jobs or database.
- No trained, calibrated or validated model, therefore no verdict.
- The bearer-token gate is a fail-closed stopgap, not a complete authentication/authorization system.
