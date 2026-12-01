# IndicDeepGuard Phase 3E — Robustness Transform Protocol

**Date:** 2026-11-29  
**Status:** `IMPLEMENTED AND TESTED` for deterministic transforms; robustness research metrics remain `NOT IMPLEMENTED` with prerequisites `BLOCKED`.

This protocol defines *preprocessing probes* only. It applies deterministic transforms to caller-supplied arrays and records exactly what happened. It does not measure robustness, accuracy, degradation, detection stability or model quality.

---

## 1. Input contract

`apply_transform` and `apply_robustness_pipeline` accept:

- `uint8` array shaped `(H, W)` grayscale or `(H, W, 3)` RGB;
- height and width of at least 4 pixels;
- a `TransformSpec` or an ordered sequence of `TransformSpec` objects.

The input array is copied before any operation. Source files are never read or written by these functions.

---

## 2. Declared transforms

| Name | Deterministic parameters | Notes |
|---|---|---|
| `jpeg` | `quality` (1–100) | In-memory OpenCV JPEG encode/decode; no temporary file. |
| `resize` | `size=(width, height)` or `scale`, `interpolation` | Explicit target geometry; no in-place resize. |
| `downscale` | `scale` in `(0, 1)` or default `0.5`, `interpolation` | `area` interpolation is available. |
| `upscale` | `scale > 1` or default `2.0`, `interpolation` | `cubic` interpolation is available. |
| `blur` | `kernel_size` (odd ≥ 3), `sigma` | Gaussian blur. |
| `noise` | `seed`, `noise_std` | `numpy.random.default_rng(seed)` Gaussian noise; same seed and shape reproduce the same array. |
| `brightness` | `brightness_delta` | Additive offset clipped to `[0, 255]`. |
| `contrast` | `contrast_factor > 0` | Centered at 128, clipped to `[0, 255]`. |
| `sharpen` | `sharpen_strength ≥ 0`, `kernel_size`, `sigma` | Weighted unsharp mask. |

`interpolation` must be one of `nearest`, `linear`, `cubic`, `area`. Invalid names, invalid ranges, non-`uint8` arrays and malformed shapes are rejected.

---

## 3. Reproducibility metadata

Every `TransformResult` records:

- transform `name`;
- full `parameters` dictionary from `TransformSpec`;
- `seed`;
- `before_shape` and `after_shape`;
- SHA-256 digests of before and after arrays;
- `provenance = "core.forensics.robustness:deterministic_in_memory_transform"`;
- `source_file_modified = false`;
- the claim boundary.

`RobustnessResult` additionally records `source_shape`, `source_sha256`, `final_shape`, `final_sha256`, `transform_count` and the ordered transform list. An empty spec sequence returns `BLOCKED` rather than silently doing nothing.

---

## 4. Source immutability

The transform functions operate on arrays, not paths. They:

1. copy the caller array;
2. produce a new output array;
3. copy the output into the result;
4. mark stored result arrays read-only.

Tests verify that the caller array is byte-identical after a pipeline and that a temporary source file's SHA-256 is unchanged. No JPEG write path is used; JPEG encoding is performed with `cv2.imencode`.

---

## 5. What is deliberately absent

The protocol does **not** provide:

- accuracy, AUC, F1, precision, recall or speed metrics;
- before/after prediction comparisons;
- "robustness score" or degradation percentage;
- a claim that any transform simulates a real manipulation method;
- a claim that a transformed synthetic fixture is research data.

Those require an authorized labelled dataset, a frozen model/checkpoint, a frozen threshold and an independently reviewed protocol. All such work remains `BLOCKED`.

---

## 6. Reporting integration

A `RobustnessResult.to_dict()` payload may be included in the `processing_config` or `descriptors` section of a `VisualForensicReport`. It remains a transform record, never a prediction. The unified report rejects descriptor payloads containing `prediction`, `fake_probability`, `real_probability`, `confidence` or `manipulation_probability` keys.

---

## 7. Status

| Item | Status |
|---|---|
| Deterministic transform implementations | `IMPLEMENTED AND TESTED` |
| Seed reproducibility | `IMPLEMENTED AND TESTED` |
| Before/after geometry and digests | `IMPLEMENTED AND TESTED` |
| Source immutability | `IMPLEMENTED AND TESTED` |
| Robustness accuracy metrics | `NOT IMPLEMENTED` |
| Authorized robustness benchmark | `BLOCKED` |

See [`PHASE_3E_IMPLEMENTATION_REPORT.md`](PHASE_3E_IMPLEMENTATION_REPORT.md) for verification evidence.
