# Phase 3H.4 — API Integration and Compatibility

**Status:** IMPLEMENTED AND TESTED (assessment and internal service); no API change made  
**Date:** 2026-12-09

## 1. Purpose

Record what was inspected in the existing Phase 3F API surface, why Phase 3H.4 adds no endpoint, and what a future video endpoint contract would need. No request or response schema was changed.

## 2. Inspected Existing Surface

| Surface | Location | Finding |
|---|---|---|
| `GET /health` | `backend/routes/inference.py` | Health payload is image/checkpoint oriented; no video fields |
| `POST /analyze` | `backend/routes/inference.py` | Image upload only; `AnalyzeResponse` has no video fields |
| Upload validation | `backend/services/inference_service.py::validate_upload` | Rejects any suffix outside `Settings.allowed_image_extensions`; MIME must match the suffix |
| Response schema | `backend/schemas/inference.py::AnalyzeResponse` | Phase 0 fields plus additive Phase 3F forensic fields; no temporal fields |
| Error envelope | `backend/app.py` HTTP exception handler | `status`, `type`, `error_type`, `error` |
| Artifacts | `/artifacts` static mount | Only the configured output directory |
| Video scoring | `pipelines/video_pipeline.py::process_video` | Experimental image-classifier frame scoring; not wired to any endpoint and not temporal analysis |
| Forensic orchestration | `core/forensics/orchestrator.py::run_visual_forensics` | Image-space analysis only |

There is no video endpoint, no video response model and no temporal evidence field in the API.

## 3. Decision

**No API change in Phase 3H.4.** Reasons:

1. No compatible existing endpoint can be extended additively: `/analyze` validates image extensions and its schema is image-shaped.
2. The integrated models are `EXPERIMENTAL_UNTRAINED`; exposing their output as a production prediction would violate the untrained-output boundary.
3. A video endpoint needs new decisions on upload limits, request timeouts, storage, authentication and response size that are outside this phase's scope.
4. Adding an endpoint would require changing `backend/` and the frontend, which Phase 3H.4 explicitly avoids.

The integrated service lives in `pipelines/video_forensic_pipeline.py` and is exercised by tests only.

## 4. Compatibility Guarantees (Verified)

- `AnalyzeResponse` legacy fields and semantics are unchanged (`tests/test_phase3h_4.py::test_regression_api_schema_unchanged`).
- Image detection and the image pipeline are unchanged (`tests/test_image_pipeline.py`, `tests/test_api.py`).
- The canonical evidence schema `indicdeepguard_forensic_evidence_v1` is unchanged; temporal evidence maps into existing `EvidenceItem` objects.
- Phase 3E localization contract `indicdeepguard_localization_contract_v1` is unchanged.
- No existing endpoint was removed, renamed or re-typed.

## 5. Proposed Future Video Endpoint Contract (Not Implemented)

A future authorized phase could add:

`POST /analyze/video` (multipart upload + query options)

```json
{
  "status": "success | partial | blocked | error",
  "type": "video",
  "filename": "sample.mp4",
  "analysis_mode": "temporal_localization",
  "models": [
    {"role": "temporal_encoder", "model_id": "...", "readiness": "EXPERIMENTAL_UNTRAINED", "checkpoint_loaded": false}
  ],
  "clip_classification": [
    {"clip_id": "CLIP_...", "clip_logit": 0.0, "uncalibrated_score": 0.5}
  ],
  "segments": [
    {"segment_id": "SEG_0000", "start_frame_index": 0, "end_frame_index": 8,
     "start_timestamp_seconds": 0.0, "end_timestamp_seconds": 0.4,
     "mean_raw_logit": 0.0, "max_uncalibrated_score": 0.5, "status": "COMPLETE"}
  ],
  "evidence": [ ... ],
  "warnings": [ ... ],
  "errors": [ ... ],
  "claim_boundary": "..."
}
```

Prerequisites before implementing it:
- explicit product decision and scoped authorization;
- upload size/duration limits and request timeout policy;
- authentication/authorization decision (the current API has none);
- sanitization: the internal `VideoMetadata.path` is an absolute filesystem path and must never be serialized to clients;
- response-size bounds for per-frame logits;
- a rule that untrained outputs are labelled experimental and never returned as production predictions;
- trained and authorized models before any prediction field is exposed.

## 6. Security Notes

- No new endpoint, no new filesystem exposure and no authentication bypass was introduced.
- The internal result contains `VideoMetadata.path`; it is never returned by an API in this phase. A future endpoint must strip it.
- No secrets or raw paths appear in evidence items.
- Synthetic test fixtures are never registered as research data.
