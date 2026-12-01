# Phase 3F Upload-to-Inference Security Review

**Scope:** the `/analyze` upload path, the new Phase 3F orchestration layer, artifact generation and frontend presentation. This is an application-code review of software behavior, not a penetration test or a production security certification.

## 1. Trust boundary

```text
Untrusted browser/client
  -> multipart HTTP body (filename, MIME, bytes, query options)
  -> FastAPI route -> validation service -> temp file
  -> worker thread (OpenCV decode, torch inference, forensic components)
  -> response JSON + static artifact files
  -> React rendering / JSON export
```

The client controls: filename, declared MIME type, byte content, byte size, `gradcam`, `threshold` and all Phase 3F query options. None of these values is trusted for filesystem paths, model selection or classification decisions.

## 2. Controls implemented in Phase 3F

| Control | Implementation | Verification |
|---|---|---|
| Extension allowlist | `validate_upload` in `backend/services/inference_service.py` uses `settings.allowed_image_extensions` | API test: `.txt` upload -> 400 `invalid_upload` |
| MIME allowlist | Same function, using `settings.allowed_image_mime_types` | API test: mismatched MIME -> 400 |
| Extension/MIME agreement | `_MIME_BY_SUFFIX` map rejects `.png` declared as `image/jpeg` | API test: mismatch -> 400 `invalid_upload` |
| Magic-byte signature | `_SIGNATURES` checks PNG/JPEG/BMP/TIFF leading bytes after the streamed read | API test: `fake.png` containing text -> 400 `invalid_upload` |
| Byte-size cap | `upload.size` hint plus cumulative 1 MiB chunk read against `INDICDEEPGUARD_MAX_UPLOAD_MB` | Existing API test plus code path preserved |
| Zero-byte rejection | `_read_limited` raises before temp-file creation | Code path preserved from Phase 0 |
| Decoded geometry limits | `ImageValidationConfig` (min 16×16, max 4096×4096, max 8,000,000 pixels) applied in `load_validated_rgb` before inference | Core test: 8×8 synthetic image -> `invalid_image` |
| Configurable limits | `INDICDEEPGUARD_MAX_IMAGE_WIDTH`, `INDICDEEPGUARD_MAX_IMAGE_HEIGHT`, `INDICDEEPGUARD_MAX_IMAGE_PIXELS` with positive-integer validation | `Settings.from_env` unit path |
| Safe temp files | `NamedTemporaryFile(delete=False, prefix="indicdeepguard_upload_", suffix=<allowlisted>)` | Code review; no user-controlled path components |
| Temp cleanup | `os.unlink(temp_path)` in `finally`, tolerant of `FileNotFoundError` | Code review; preserved behavior |
| Filename sanitization | Response filename is `Path(upload.filename).name`; report source reference is a basename; artifact stem is sanitized and hashed | Code review; no traversal in returned fields |
| Path traversal in new paths | No user-supplied path reaches `output_dir`; preview artifacts use `_safe_artifact_stem` | Code review |
| No per-request model reload | `load_model` is called inside the orchestrator and backed by the shared thread-safe cache | Core test counts checkpoint loads: two orchestration runs -> one weight load |
| No event-loop blocking | `asyncio.to_thread(run_visual_forensics, ...)` wraps all decoding, inference and forensic work | Code review; preserved Phase 0 async boundary |
| Typed option validation | FastAPI `Query` constraints plus `build_analysis_options`/`build_transform_spec` allowlists | API test: unknown transform -> 400 `invalid_options` |
| Error sanitization | New forensic sections log exceptions server-side but return only fixed reason strings; no raw exception text, traceback or content in new fields | Core test serialized payload contains no `/tmp/` paths |
| No new secret/persistence | No credential, token, external upload, database or new directory outside the configured output dir | Code review |
| No image-content logging | No byte dumps, pixel values or image hashes from user uploads are written to logs by the integration layer | Code review |
| No heuristic-to-decision laundering | Heuristic scores remain under `forensics.suspicious_regions` with `score_kind="heuristic_anomaly_score"`; top-level decision keys unchanged | API/core tests assert absent top-level heuristic/mask keys |
| No fabricated localization | Localization reports `UNAVAILABLE` with implementation status `NOT IMPLEMENTED` and emits no mask | API/core tests |
| Robustness immutability | Transforms run in memory on a decoded copy; `source_immutable=True`, before/after hashes emitted | Core/API preview tests |
| Protected checkpoints | No code writes to `best_model.pth` or `training/model.pth`; hashes verified in the test suite | Two SHA-256 assertions in `tests/test_phase3f.py` |

## 3. Residual limitations — NOT resolved in Phase 3F

1. **No authentication or authorization.** `/health`, `/analyze`, `/artifacts/*`, `/docs` and `/openapi.json` remain public. This predates Phase 3F and is deliberately unchanged to preserve the API contract. Do not expose the service to an untrusted network without an authenticating reverse proxy.
2. **Multipart parsing happens before application validation.** Starlette parses the entire multipart body before `validate_upload` runs, so a very large body can consume proxy/disk resources first. Deploy behind a reverse proxy with a request-body limit; the application `upload.size`/streamed cap is not a substitute for an ASGI-level or proxy-level limit.
3. **No rate limiting, concurrency semaphore or per-client quota.** Concurrent requests can saturate the inference thread pool, CPU or GPU. The default executor bounds concurrency but does not provide fairness.
4. **Unauthenticated static artifact mount.** `/artifacts` serves the whole configured output directory. `_safe_stem` prevents traversal and the new robustness preview uses a content-derived hash suffix, but the legacy Grad-CAM stem can still collide for identical original filenames, and any non-analysis file placed in `outputs/` would be served. Add access control/TTL cleanup at deployment time; do not place secrets in `outputs/`.
5. **Decoder attack surface remains.** Signature checks are a cheap sanity filter, not a full format parser. `cv2.imread` still parses attacker-supplied image structures. OpenCV is the existing trusted decoder; sandboxing/isolating the worker process is outside this phase.
6. **Error-envelope inconsistency predates Phase 3F.** FastAPI `RequestValidationError` (e.g. missing `file`, `threshold > 1`) and Starlette static 404s still use the default `{"detail": ...}` body instead of the custom `{status,type,error_type,error}` envelope. Clients must handle both shapes; no existing status code was changed.
7. **Derived dimensions are validated after full decode.** The byte-size cap bounds work, and pixel limits are applied before inference, but a crafted image can still force a large in-memory decode before `validate_image_array` rejects it. The proxy body limit plus byte cap are the practical controls.
8. **Temp-file permissions follow process umask.** Files are deleted in `finally`, but a hard crash or kill can leave them. Use a restricted-umask process or tmpfs in deployment; no new persistence was introduced by Phase 3F.
9. **Frontend trust of backend URLs.** `artifactUrl()` passes through absolute `http(s)` URLs from the API to `<img src>`. React escaping prevents DOM XSS; there is no CSP and no host allowlist. A compromised backend could cause outbound image requests from the browser.
10. **No live browser-to-backend penetration verification.** Verification used `fastapi.testclient.TestClient`, synthetic fixtures, `npm run lint` and `npm run build`. No live external service, no real user data and no adversarial fuzzing campaign were run.
11. **Missing `/favicon.svg` in the frontend** produces a harmless 404; unrelated to inference security but noted for completeness.

## 4. Explicit non-goals

- No change to authentication, CORS defaults or `/health` disclosure.
- No change to Grad-CAM artifact URL shape or the existing `outputs/` mount.
- No downloaded datasets/weights, no training, no research metrics.
- No model-generated localization, no calibrated uncertainty, no validated robustness benchmark.
- No external network uploads from the application code.
- No commits, pushes, merges, branch switches or protected-checkpoint modifications.

## 5. Safe deployment checklist (operator action, not code in this phase)

1. Bind to `127.0.0.1` and terminate TLS/authentication at a reverse proxy.
2. Enforce a proxy-level `Content-Length`/body limit and connection rate limit.
3. Keep `INDICDEEPGUARD_MAX_UPLOAD_MB` aligned with `VITE_MAX_UPLOAD_MB`; optionally lower `INDICDEEPGUARD_MAX_IMAGE_*` limits.
4. Keep `outputs/` non-sensitive, with periodic cleanup and no other files.
5. Set `INDICDEEPGUARD_CORS_ORIGINS` to the exact frontend origin.
6. Run the process with a restrictive umask and no access to unrelated filesystem paths.
7. Re-verify the two protected checkpoint SHA-256 values after any deployment change.
