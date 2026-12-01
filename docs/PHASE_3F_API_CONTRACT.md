# Phase 3F API Contract

`/analyze` is extended additively. No new endpoint is introduced and `/health` is unchanged.

## 1. Endpoints

| Method | Path | Contract |
|---|---|---|
| GET | `/health` | Unchanged Phase 0 health payload |
| POST | `/analyze` | Multipart upload plus original and optional forensic query parameters |
| GET | `/artifacts/<name>` | Existing static Grad-CAM/preview artifact mount; no authentication |

## 2. `/analyze` request

Required multipart field: `file`.

Original query parameters:

| Name | Type | Default | Notes |
|---|---|---|---|
| `gradcam` | bool | `true` | Generates a real Grad-CAM artifact when possible |
| `threshold` | float | server default | `0 <= threshold <= 1`; invalid values produce HTTP 422 |

Phase 3F additive query parameters:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `forensics` | bool | `true` | Include the nested forensic report and component statuses |
| `include_regions` | bool | `true` | Include heuristic suspicious-region rankings |
| `include_descriptors` | bool | `true` | Include frequency/spatial descriptor summaries |
| `include_uncertainty` | bool | `true` | Include non-calibrated review guidance |
| `include_localization` | bool | `false` | Report explicit model-localization availability |
| `include_robustness` | bool | `false` | Include a deterministic transform preview |
| `robustness_transform` | string | none | One of `jpeg`, `resize`, `downscale`, `upscale`, `blur`, `noise`, `brightness`, `contrast`, `sharpen` |
| `robustness_value` | float | transform default | Optional transform parameter |
| `robustness_seed` | int | `0` | `0 <= seed <= 2^32-1` |
| `compare_transformed_prediction` | bool | `false` | Exploratory original-versus-transformed comparison; requires robustness preview |

A supplied `robustness_transform` implies `include_robustness=true` when `forensics=true`.

## 3. Success response

The original fields remain authoritative:

```json
{
  "status": "success",
  "type": "image",
  "filename": "image.png",
  "prediction": "FAKE",
  "fake_probability": 0.54,
  "real_probability": 0.46,
  "confidence": 0.54,
  "threshold": 0.5,
  "model": "EfficientNet-B0",
  "inference_time_ms": 12.3,
  "explanation": "...",
  "artifacts": {"gradcam": {"url": "/artifacts/image_gradcam.jpg"}}
}
```

Additional fields:

| Field | Type | Meaning |
|---|---|---|
| `forensics` | object or null | Existing `indicdeepguard_visual_forensics_v1` report |
| `components` | object or null | Per-component actual runtime and implementation statuses |
| `processing` | object or null | Preprocessing profiles, options and validation limits |
| `limitations` | array or null | Explicit claim boundaries and unsupported capabilities |
| `provenance` | object or null | Sources and immutability statements |
| `robustness_preview` | object or null | Transform preview or explicit not-supported state |

When `forensics=false`, the additive fields are `null`; the legacy fields are unchanged.

### 3.1 Nested `forensics` report

`forensics` uses the Phase 3E schema unchanged:

```json
{
  "schema": "indicdeepguard_visual_forensics_v1",
  "status": "SUCCESS",
  "input_metadata": {"width": 128, "height": 96, "coordinate_space": "original_pixel"},
  "model_identity": {"model_id": "efficientnet_b0_v1", "version": "1.0.0"},
  "prediction": {"status": "SUCCESS", "prediction": "FAKE", "fake_probability": 0.54},
  "suspicious_regions": [
    {
      "patch_id": "patch_0000",
      "region": {"x1": 0, "y1": 0, "x2": 16, "y2": 16, "normalized": [0.0, 0.0, 0.125, 0.16666667]},
      "heuristic_anomaly_score": 0.42,
      "score_kind": "heuristic_anomaly_score",
      "claim_boundary": "..."
    }
  ],
  "descriptors": {"status": "COMPLETED", "frequency": {}, "spatial": {}},
  "gradcam": {"status": "SUCCESS", "url": "/artifacts/image_gradcam.jpg"},
  "uncertainty": {"outcome": "DECIDABLE", "calibrated": false, "calibration_status": "NOT IMPLEMENTED"},
  "processing_config": {},
  "provenance": {},
  "limitations": [],
  "component_availability": {},
  "claim_boundary": "..."
}
```

Rules:

- heuristic scores are never converted into probabilities or decisions;
- descriptor sections never contain `prediction`, `fake_probability`, `real_probability`, `confidence` or `manipulation_probability`;
- no model-generated mask or mask URL is produced;
- `gradcam` contains a public artifact URL, never a private filesystem path;
- `uncertainty` is not calibrated.

### 3.2 Nested `components`

Each entry has this shape:

```json
{
  "name": "suspicious_regions",
  "status": "SUCCESS",
  "implementation_status": "IMPLEMENTED AND TESTED",
  "reason": "Deterministic heuristic patch ranking completed.",
  "details": {"patch_count": 105}
}
```

`status` uses only `SUCCESS`, `NOT_SUPPORTED`, `UNAVAILABLE`, `INVALID`, `MISSING`. `implementation_status` uses only the five canonical implementation strings. The two vocabularies are never merged.

### 3.3 Nested `robustness_preview`

```json
{
  "status": "SUCCESS",
  "preview_url": "/artifacts/image_robust_preview.png",
  "source_immutable": true,
  "transform_count": 1,
  "transforms": [
    {"name": "jpeg", "seed": 7, "before_shape": [96, 128, 3], "after_shape": [96, 128, 3], "parameters": {}}
  ],
  "before_sha256": "...",
  "after_sha256": "...",
  "comparison": {
    "status": "COMPLETED",
    "kind": "exploratory_prediction_comparison",
    "transformed": {"prediction": "FAKE", "fake_probability": 0.55},
    "claim_boundary": "..."
  },
  "claim_boundary": "..."
}
```

No accuracy, degradation, calibration or benchmark metric is returned.

## 4. Errors

Existing error behavior is preserved:

| Condition | HTTP | `error_type` |
|---|---|---|
| Unsupported extension, bad MIME, signature mismatch, empty/large upload | 400 | `invalid_upload` |
| Invalid forensic option or transform | 400 | `invalid_options` |
| Missing image | 400 | `not_found` |
| Unsupported format from pipeline | 415 | `unsupported_format` |
| Undecodable image | 400 | `invalid_image` |
| Preprocessing failure | 400 | `preprocessing_error` |
| Model unavailable | 503 | `model_unavailable` |
| Explicitly unsupported capability | 501 | `not_supported` |
| Other inference failure | 500 | `inference_error` |

The custom HTTP error envelope remains:

```json
{"status": "error", "type": "api", "error_type": "invalid_upload", "error": "..."}
```

## 5. Examples

Default forensic analysis:

```bash
curl -X POST "http://127.0.0.1:8000/analyze?gradcam=false" \
  -F "file=@/path/to/image.jpg"
```

Legacy-only response shape:

```bash
curl -X POST "http://127.0.0.1:8000/analyze?gradcam=false&forensics=false" \
  -F "file=@/path/to/image.jpg"
```

Exploratory robustness preview:

```bash
curl -X POST "http://127.0.0.1:8000/analyze?include_robustness=true&robustness_transform=jpeg&robustness_value=80&robustness_seed=7&compare_transformed_prediction=true" \
  -F "file=@/path/to/image.jpg"
```

## 6. Compatibility notes

- The classifier still loads the cached Phase 0 checkpoint; no `model_id` query parameter is exposed because only `efficientnet_b0_v1` is supported by the cached pipeline.
- Top-level `heuristic_anomaly_score` and `localization_mask` remain absent; forensic concepts are nested under `forensics` and explicitly labelled.
- Uploaded filenames are reduced to basenames; private filesystem paths are not added by Phase 3F.
- The static artifact mount is unchanged and remains unauthenticated; deployment hardening is documented separately.
