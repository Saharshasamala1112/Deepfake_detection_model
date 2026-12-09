# Phase 3H.5 — Video API Security Protocol

**Status:** IMPLEMENTED AND TESTED (software security controls only)  
**Date:** 2026-12-09

## 1. Purpose

Record the security posture of the experimental `/analyze/video` endpoint: what it enforces, what it deliberately refuses, and what remains a deployment prerequisite.

## 2. Authentication: Fail-Closed Bearer Token

The repository has **no authentication system** (the existing API is unauthenticated). Rather than add an unauthenticated sensitive endpoint, `/analyze/video` is:

1. **Disabled by default.** Without `INDICDEEPGUARD_VIDEO_API_ENABLED=true`, every request returns `503 video_api_disabled`.
2. **Token-gated.** Without `INDICDEEPGUARD_VIDEO_API_TOKEN`, every request returns `503 video_api_token_not_configured`.
3. **Bearer-only.** Missing, malformed or non-bearer headers return `401 unauthorized`.
4. **Constant-time compared.** `hmac.compare_digest` over UTF-8 bytes; no timing shortcut.

There is no flag that bypasses these checks; enabling the endpoint requires explicit operator configuration. No secret is hardcoded, echoed or logged.

This is a stopgap. A real deployment needs the repository's chosen authentication/authorization system, role separation, rate limiting and secret management. Documented as a blocker, not simulated.

## 3. Authorization

The minimal model is single-role: a valid bearer token authorizes the experimental analysis. There is no per-user or per-dataset authorization, and no dataset eligibility is implied by API access. A future system must add roles and audit logging.

## 4. Upload Validation

Order of checks:

1. `filename` extension against `allowed_video_extensions` (`415` otherwise).
2. Declared MIME type: generic (`""`, `application/octet-stream`) is allowed; any other value must match the extension's video MIME type (`400` otherwise). Filename and MIME are never trusted as content proof.
3. Declared size (`upload.size`) against the active limit (`413`).
4. Streaming write with a hard byte counter (`413` when exceeded; empty input `400`).
5. Real container/codec validation by Phase 3H.1 OpenCV ingestion (corrupted/unsupported → explicit `422`/`400`, never a prediction).

No signature is treated as sufficient on its own: a file with a valid extension and MIME but undecodable content is rejected by the ingestion stage.

## 5. Temporary-File Handling

- Unique names via `tempfile.NamedTemporaryFile(prefix="indicdeepguard_video_", suffix=..., delete=False)`.
- The caller-supplied filename is used only for its extension and a neutralized display basename; it never becomes a path.
- The upload is streamed in 1 MiB chunks and never fully buffered in memory.
- Cleanup occurs in `finally` on success, input failure, model failure, pipeline exception and response-serialization failure.
- Partial writes are removed before an error propagates (including an interrupted stream read).
- No permanent upload storage and no caller-controlled output path.
- Client disconnects/cancellation cannot always be observed by a synchronous handler; the `finally` cleanup covers every exception that unwinds the request. This limitation is explicit.

## 6. Path Safety

- `../` and `..\\..\\` filename components are neutralized to a basename.
- Temporary files live in the system temp directory with generated names.
- `VideoMetadata.path` (an absolute server path) is removed from the API response.
- Pipeline error messages are sanitized by replacing the temporary path and its directory with `<upload>` / `<upload-directory>`.
- Unexpected exceptions return a fixed generic message; exception text and stack traces are never serialized.

## 7. Artifact Exposure

- The video route writes no artifacts and returns no `artifacts` field.
- The existing `/artifacts` static mount is unchanged and not referenced by the video route.
- No arbitrary file retrieval is possible through the endpoint.

## 8. Resource and Concurrency Controls

- Upload size, video duration, frame dimensions, sampled frames, clip length and stride are bounded by existing settings.
- A process-local lock allows one video analysis at a time; concurrent requests get `429 busy` instead of exhausting memory.
- Only sampled frames are decoded; clips are processed sequentially.
- The threadpool bounds the number of waiting requests.
- No queue, broker or background executor was introduced.

## 9. Secret Handling

- The token comes only from the environment.
- It is never included in responses, errors or documentation examples (tests use a clearly synthetic value).
- No `.env` file or credential is committed.

## 10. Threat Model Summary

| Threat | Control |
|---|---|
| Unauthenticated access | Disabled by default + bearer token |
| Token guessing | Constant-time comparison; operator-controlled secret |
| Oversized upload / memory exhaustion | Declared-size check + bounded streaming + 413 |
| Long/deep video exhaustion | Duration, dimension, frame and clip limits |
| Concurrent processing exhaustion | Single-slot lock + 429 |
| Path traversal / arbitrary write | Generated temp names; basename-only display |
| Path disclosure | Metadata path removed; error sanitization |
| Artifact exposure | No artifacts written or returned |
| MIME/extension spoofing | MIME consistency + real OpenCV ingestion |
| Malformed/corrupted input | Explicit 4xx, never a fabricated verdict |
| Untrained output treated as detection | `verdict_available: false`, explicit capability status |

## 11. Deployment Prerequisites

Before this endpoint is exposed beyond local software testing:

- a real authentication and authorization system with roles and audit logging;
- TLS termination and secret management;
- rate limiting and request timeouts;
- a trained, independently validated model with an approved evidence path;
- an explicit decision on upload retention and privacy handling;
- dataset authorization separate from API access.

## 12. Limitations

- Single shared token; no revocation mechanism beyond changing the environment.
- No request timeout for a hung synchronous analysis.
- Process-local concurrency control only (not multi-worker aware).
- No audit log of video requests.
