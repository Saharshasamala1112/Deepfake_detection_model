# Phase 3F Integration Architecture

**Status:** software integration architecture; no research or production claim.

Phase 3F connects the existing Phase 0 image classifier with the deterministic Phase 3E forensic components through one orchestration module. It does not add a second report schema, model loader, preprocessing implementation or API endpoint.

## 1. Design boundaries

| Boundary | Decision |
|---|---|
| Canonical classifier | `pipelines/image_pipeline.process_image` using the cached EfficientNet-B0 model |
| Model identity | `efficientnet_b0_v1`; one logit; `sigmoid(logit)` is FAKE probability and is not calibrated |
| Report schema | Existing `indicdeepguard_visual_forensics_v1` from `core/forensics/visual_report.py` |
| Legacy evidence schema | `indicdeepguard_forensic_evidence_v1` remains unchanged |
| New endpoint | None; `/analyze` is extended additively |
| New model loading | None; `load_model` is called once per orchestration run and the cache prevents weight reloading |
| New training/evaluation | None; all research gates remain blocked |

## 2. Data flow

```text
HTTP POST /analyze (multipart file + query options)
  -> backend.services.inference_service
       - extension allowlist
       - MIME allowlist and extension/MIME agreement
       - byte-size cap (streamed in 1 MiB chunks)
       - magic-byte signature validation
       - safe temporary file (allowlisted suffix, basename only)
  -> asyncio.to_thread(run_visual_forensics, ...)
       -> image geometry validation (original pixels)
       -> cached classifier + canonical 128x128 preprocessing
       -> one process_image call (prediction, optional Grad-CAM)
       -> optional forensic components:
            - suspicious-region heuristic patch grid
            - whole-image frequency/spatial descriptors
            - uncertainty review (non-calibrated)
            - localization availability declaration
            - deterministic robustness transform preview
       -> VisualForensicReport (existing schema)
  -> AnalyzeResponse
       - original Phase 0 fields unchanged
       - additive forensics, components, processing, limitations,
         provenance and robustness_preview fields
  -> React Dashboard / ResultCard / ForensicReport
```

## 3. Orchestration module

`core/forensics/orchestrator.py` exposes:

- `ForensicAnalysisOptions` — validated component switches, threshold, transform specs and validation configuration.
- `ImageValidationConfig` — original-pixel geometry and pixel-count limits.
- `ComponentExecution` — one component's **actual run status** plus its separate implementation status.
- `OrchestratedForensicAnalysis.to_dict()` — legacy prediction fields plus additive forensic sections.
- `run_visual_forensics()` — the single end-to-end entry point.
- `build_transform_spec()` — allowlisted API-to-transform translation.
- `orchestration_capability_report()` — honest capability declaration.

### 3.1 Failure isolation

The classifier result is computed first and remains authoritative. Optional components catch their own failures and record `UNAVAILABLE` or `NOT_SUPPORTED`; they never replace the prediction with a heuristic score, never invent a mask and never change the confidence.

Failure isolation is covered by `tests/test_phase3f.py`: a forced suspicious-region exception still leaves the classifier `SUCCESS` and reports the region component as `UNAVAILABLE`.

### 3.2 Status separation

Runtime statuses come from `RUNTIME_STATUSES`:

`SUCCESS`, `NOT_SUPPORTED`, `UNAVAILABLE`, `INVALID`, `MISSING`.

Implementation statuses come from `IMPLEMENTATION_STATUSES`:

`IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

A component is never marked `SUCCESS` merely because its Python interface exists. For example, model-generated localization is declared `NOT IMPLEMENTED`; when requested it reports runtime `UNAVAILABLE` and produces no mask.

## 4. Preprocessing profiles

Two distinct profiles remain separate:

1. **Classifier profile** (`core.preprocessing`): uint8 RGB, 128×128 resize, ImageNet normalization, tensor `(1, 3, 128, 128)`. Used by `process_image` and the optional transformed-image comparison.
2. **Forensic profile** (`core.forensics.features`): uint8 RGB/grayscale converted to grayscale float64 in `[0, 1]`, no resize. Region coordinates are reported in original image pixels and normalized image-relative coordinates.

`visual_report.claim_boundary` records this separation in the report.

## 5. Component behavior

| Component | Implementation | Runtime behavior in Phase 3F |
|---|---|---|
| Image validation | IMPLEMENTED AND TESTED | `SUCCESS` after geometry checks; `ForensicAnalysisError` before inference otherwise |
| Classifier | IMPLEMENTED AND TESTED | `SUCCESS` only from the existing pipeline result |
| Suspicious regions | IMPLEMENTED AND TESTED | Heuristic rankings with `heuristic_anomaly_score`; `NOT_SUPPORTED` when disabled, `UNAVAILABLE` on failure |
| Frequency/spatial descriptors | IMPLEMENTED AND TESTED | Whole-image descriptive summaries; no decision keys anywhere in the payload |
| Grad-CAM | IMPLEMENTED AND TESTED | `SUCCESS` only when the pipeline generated a real artifact; URL is exposed, filesystem path is not added to new sections |
| Uncertainty review | IMPLEMENTED AND TESTED | `INCONCLUSIVE`/`REVIEW_RECOMMENDED`/`DECIDABLE` heuristic margin; `calibrated=False` |
| Model localization | NOT IMPLEMENTED | `UNAVAILABLE` when requested, `NOT_SUPPORTED` otherwise; no mask or mask URL |
| Robustness preview | IMPLEMENTED AND TESTED | Deterministic in-memory transform, source unchanged, hashes and parameters emitted; no accuracy/degradation metric |

## 6. Report assembly

`build_visual_forensic_report()` receives:

- original-image metadata and SHA-256;
- sanitized model identity (checkpoint basename only);
- `PredictionRecord.from_image_result()` preserving classifier status;
- explicitly labelled heuristic regions;
- descriptor payloads validated against forbidden decision keys;
- Grad-CAM URL state with claim boundary;
- uncertainty assessment with `calibration_status="NOT IMPLEMENTED"`;
- processing configuration, provenance, limitations and component availability.

The API does **not** create a second report. The same object is serialized under `forensics` in the `/analyze` response.

## 7. Robustness preview

When requested, one allowlisted transform is applied in memory through `core.forensics.robustness`. The preview includes:

- transform name, seed and full parameters;
- before/after shape and SHA-256;
- `source_immutable=True`;
- artifact URL for the transformed preview;
- optional exploratory original-versus-transformed prediction comparison.

The comparison explicitly states that it is not a validated robustness benchmark, accuracy measurement or degradation estimate. The frontend never computes or displays an accuracy/delta percentage.

## 8. Security posture

Implemented in Phase 3F:

- byte size cap and streamed read;
- magic-byte signature validation and extension/MIME agreement;
- configurable decoded pixel/dimension limits;
- basename-only returned filename and allowlisted temp suffix;
- temporary upload deletion in `finally`;
- no user-selected output directory;
- no private filesystem paths in the new forensic sections;
- no upload bytes or image content logged by the integration layer.

Residual limitations are documented in `docs/PHASE_3F_SECURITY_REVIEW.md`; authentication, rate limiting and public deployment hardening remain outside this phase.

## 9. Contract preservation

- `GET /health` fields and `supported_capability` are unchanged.
- `POST /analyze` still accepts `file`, `gradcam` and `threshold`.
- Success still returns uppercase `REAL`/`FAKE`, uncalibrated probabilities and the original artifact URL shape.
- Existing error types and HTTP codes remain in force; new option errors use `invalid_options` with HTTP 400.
- `forensics=false` suppresses evidence sections while retaining the legacy result fields.
- Top-level `heuristic_anomaly_score` and `localization_mask` remain absent; heuristic scores appear only inside the explicitly nested forensic report.

## 10. Exact next recommended phase

**Phase 3G — authorised real-data integration and research validation.** It must start only after an eligible dataset, accepted licence terms, provenance/consent package, protected split and scoped written approval exist. Phase 3F does not unblock research accuracy, calibration, localization or robustness claims.
