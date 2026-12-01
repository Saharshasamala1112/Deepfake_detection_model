# IndicDeepGuard Phase 3E — Visual Forensics Design

**Date:** 2026-11-29  
**Status:** `IMPLEMENTED AND TESTED` for deterministic software; research interpretation remains `BLOCKED`.

Phase 3E adds visual-forensic *organization* around software that already existed in Phases 3A–3D. It does not add a trained detector, a validated localization model, calibrated uncertainty or a research result.

Only these implementation statuses are used in Phase 3E reports: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Existing functionality reused, not duplicated

| Existing capability | Reused by Phase 3E |
|---|---|
| `core/preprocessing.py` | Canonical 128×128 ImageNet-normalized classifier input remains unchanged. Phase 3E descriptors use a separate, explicitly declared profile and never replace it. |
| `core/model.py` | One-logit EfficientNet-B0 where a higher logit means `FAKE` remains the only prediction source. |
| `core/visual/frequency.py` | FFT, DCT and high-frequency descriptors are called directly by `batch_forensic_descriptors`. |
| `core/visual/spatial.py` | Texture, boundary, resampling and compression descriptors are called directly by the same wrapper. |
| `core/experiments/descriptors.py` | Distribution analysis remains separate; Phase 3E does not turn it into a classifier. |
| `core/evaluation/metrics.py` | Metric, threshold and calibration contracts remain unchanged. No research metric is computed by Phase 3E. |
| `core/explainability/evidence.py` and `core/forensics/report.py` | Existing `EvidenceItem` and `ForensicReport` contracts remain unchanged. Phase 3E adds a parallel visual report; the old schema is still `indicdeepguard_forensic_evidence_v1`. |
| `core/gradcam.py` | Grad-CAM remains an optional artifact supplied by the existing inference result. Phase 3E only records its declared status. |
| `core/interfaces/contracts.py` | Runtime statuses (`SUCCESS`, `NOT_SUPPORTED`, `UNAVAILABLE`, `INVALID`, `MISSING`) are reused for localization and prediction reporting. |

---

## 2. Preprocessing boundary

Two profiles are kept distinct:

| Profile | Used for | Contract |
|---|---|---|
| Classifier preprocessing | Prediction only | RGB → 128×128 resize → tensor → ImageNet normalization, from `core/preprocessing.py`. |
| Forensic descriptor preprocessing | Descriptors and review heuristics only | `uint8` RGB or grayscale → grayscale `float64` in `[0, 1]`; **no resize**; coordinates stay in original pixel space. |

The forensic profile is serialized in `FORENSIC_PREPROCESSING_PROFILE`. A descriptor is never fed back into the classifier and is never converted into a REAL/FAKE score.

---

## 3. Image-level and patch-level analysis

### 3.1 Per-patch descriptors

`ForensicFeatureConfig` selects from six deterministic descriptor groups:

| Feature group | Keys |
|---|---|
| `texture_inconsistency` | `texture_mean`, `texture_std` |
| `boundary_artifact` | `boundary_ratio`, `boundary_mean` |
| `resampling_artifact` | `resampling_mean`, `resampling_std` |
| `frequency_anomaly` | `high_frequency_ratio`, `spectral_spread` |
| `compression_inconsistency` | `compression_ratio`, `compression_boundary_mean` |
| `local_discontinuity` | `local_discontinuity_ratio`, `max_mean_jump` |

Each feature is independently configurable through `features`, `block_size`, `high_frequency_cutoff`, `epsilon`, `round_digits`, `frequency_config` and `spatial_config`. Invalid names, duplicates, non-`uint8` arrays, malformed shapes and arrays smaller than 4×4 are rejected.

### 3.2 Patch grid

`PatchGridConfig` declares:

- `patch_size` (default 16 px);
- `stride` (default 8 px, never greater than `patch_size`);
- `max_regions` (default 256);
- `top_k` (default 8);
- `include_partial` (default `false`).

`generate_patch_regions` returns row-major `PixelRegion` objects in half-open original-pixel coordinates `[x1, x2) × [y1, y2)`. A `PixelRegion` validates integer, non-negative and ordered boundaries and can emit normalized `[0, 1]` coordinates only when supplied with the original image dimensions.

### 3.3 Image-level summary

`analyze_suspicious_regions` returns:

- original `image_height` and `image_width`;
- `coordinate_space = "original_pixel"`;
- the exact preprocessing and grid/config dictionaries;
- deterministic per-descriptor mean/std/min/max over all patches;
- the `top_k` ranked regions with their full pixel rectangles;
- explicit claim boundaries and provenance on every region.

When no valid full patch exists, the result is `BLOCKED` with an empty region list. No region is guessed to fill the gap.

---

## 4. Heuristic anomaly score

The `heuristic_anomaly_score` is computed by:

1. min-max normalizing each descriptor column across the emitted patch grid;
2. taking the arithmetic mean over descriptor keys;
3. rounding to six decimals.

If a descriptor has zero spread across patches, it contributes `0.0`; it is not amplified into an anomaly. The score is a **ranking signal for triage only**.

It is serialized with:

- `score_kind = "heuristic_anomaly_score"`;
- `provenance = "core.forensics.regions:heuristic_patch_grid"`;
- `claim_boundary` stating that it is not a model-generated mask, calibrated manipulation probability, ground-truth annotation or proof of tampering.

`evidence_from_suspicious_regions` reuses the existing `EvidenceItem(kind="suspicious_region")` container with normalized coordinates. It never labels the region as model-generated or annotated.

---

## 5. Whole-image frequency/spatial descriptors

`batch_forensic_descriptors` wraps the existing Phase 3B extractors and adds:

- deterministic feature names;
- the existing extractor configuration dictionaries;
- a claim boundary separating descriptors from predictions.

It rejects no new model and performs no inference. It is independently testable with a caller-supplied tensor and remains separate from `PredictionRecord` in the unified report.

---

## 6. Claim boundary

> Deterministic descriptors and heuristic region rankings are review aids. They are not trained classifiers, calibrated probabilities, validated manipulation localization, ground-truth masks, robustness metrics or proof of a specific manipulation method. No accuracy or generalization claim is made.

---

## 7. Status

| Item | Status |
|---|---|
| Deterministic patch descriptors | `IMPLEMENTED AND TESTED` |
| Pixel-grid coordinates and boundary validation | `IMPLEMENTED AND TESTED` |
| Whole-image frequency/spatial wrapper | `IMPLEMENTED AND TESTED` |
| Heuristic region ranking | `IMPLEMENTED AND TESTED` |
| Model-generated suspicious-region localization | `NOT IMPLEMENTED` |
| Research-validated forensic interpretation | `BLOCKED` |

See [`PHASE_3E_IMPLEMENTATION_REPORT.md`](PHASE_3E_IMPLEMENTATION_REPORT.md) for verification evidence.
