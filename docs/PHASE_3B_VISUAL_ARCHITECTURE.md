# IndicDeepGuard Phase 3B — Visual Architecture

**Status:** `IMPLEMENTED AND TESTED` for software modules; research validation `BLOCKED`.

This document describes the modular visual components added in Phase 3B. It is an implementation description, not a performance ranking or a research result. No accuracy, calibration, cross-dataset generalization, Indic-language detection or production-readiness claim is made.

Only the permitted implementation statuses are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Canonical baseline (preserved)

**Status: `IMPLEMENTED AND TESTED`**

`core/model.py` remains the canonical Phase 0 EfficientNet-B0 model with one output logit, where a higher logit means FAKE. Phase 3B adds a wrapper catalog but does not change the backbone, the classifier shape `(1, 1280)`, the centralized `core/preprocessing.py` transform, or the safe `core/checkpoint.py` loader.

`best_model.pth` and `training/model.pth` were not touched. The verified compatible checkpoint remains `best_model.pth` (raw state dict, 360 tensors, strict key/shape match). The legacy `training/model.pth` remains incompatible and is not loaded.

The legacy factory `build_image_model("efficientnet_b0")` is unchanged: it builds the canonical model from scratch, refuses `pretrained=True`, and still raises `UnsupportedArchitectureError` matching `NOT IMPLEMENTED` for `build_image_model("xception_style")`. This preserves the Phase 3A regression contract.

---

## 2. Xception-style detector (new)

**Status: `IMPLEMENTED AND TESTED`**

`core/models/xception.py` provides `XceptionStyleDetector` and a reusable `DepthwiseSeparableConv` block:

- depthwise `3×3` convolution followed by pointwise `1×1` convolution, each with batch normalization and ReLU;
- residual add when stride is 1 and channel counts match;
- modular feature stages at approximately 32/64/128/256/512 channels, controlled by a validated `width_multiplier`;
- global average pooling and a two-layer classifier with dropout;
- output is exactly one logit per image `(B, 1)`, preserving the FAKE-positive convention;
- `gradcam_target_layer()` exposes the final feature block for inspection without inventing localization.

`core/models/configs.py` defines `XceptionConfig` with an explicit `model_id` (`xception_v1`), `version` (`1.0.0`), validated input size, `num_classes=1`, `width_multiplier`, `dropout` and `classifier_hidden`. It is frozen and serializable. Inputs smaller than `64×64` are rejected.

The model is **from scratch**. No weight file is bundled and no download is attempted. `pretrained=True` is accepted only when the caller supplies an explicit, verified local `pretrained_weights_path`; otherwise construction fails with a clear message. Caller-supplied weights are loaded through `load_safely(..., weights_only=True)` and strict `validate_state_dict` checks, with an optional architecture match check.

Claim boundary: the forward pass, shape contract, validation and safe loading are unit-tested. The architecture is **untrained** in this checkout. It is not a validated detector.

---

## 3. Frequency-domain feature extractor (new)

**Status: `IMPLEMENTED AND TESTED`**

`core/visual/frequency.py` provides deterministic descriptors that are deliberately separate from predictions:

| Method | Output columns |
|---|---|
| `fft_magnitude` | mean, standard deviation of normalized centered FFT magnitude |
| `dct` | mean, standard deviation of normalized DCT magnitude |
| `high_frequency_artifact` | high-frequency map mean, map maximum, high-frequency energy ratio |

`FrequencyFeatureConfig` validates method names, uniqueness, normalization mode (`none`, `log1p`, `minmax`, `zscore`), the high-frequency cutoff ratio and a positive epsilon. All maps use batch-local normalization; there are no learned parameters and no weights.

`extract_frequency_features` validates `(B, 3, H, W)` float input with `H,W >= 16` and finite values, converts to grayscale with fixed coefficients, and returns a `FrequencyFeatures` object containing a `(B, F)` feature vector, a JSON-safe summary and optional maps. Column names come from `frequency_feature_names(config)` and are deterministic.

Claim boundary: frequency anomalies are **not** proof of manipulation, are **not** predictions, and are **not** validated localization. These features may only be used later in an ablatable trained branch under authorised data.

---

## 4. Spatial artifact interface (new)

**Status: `IMPLEMENTED AND TESTED`**

`core/visual/spatial.py` provides descriptive spatial summaries:

| Descriptor | Meaning |
|---|---|
| `texture_inconsistency` | mean and standard deviation of within-patch grayscale variation |
| `boundary_artifact` | mean and 95th-percentile gradient magnitude |
| `resampling_pattern` | mean and standard deviation of the downsample/upsample residual |
| `compression_artifact` | block-boundary difference ratio and boundary mean |

`SpatialArtifactConfig` validates feature names, uniqueness, `patch_size`, `block_size` and epsilon. `extract_spatial_artifact_features` validates the same input contract as the frequency extractor and returns a `SpatialArtifactFeatures` object with a `(B, 8)` vector for the default configuration, a JSON-safe summary and a maps dictionary. Column names come from `spatial_feature_names(config)`.

Claim boundary: these are statistical descriptors only. They do **not** localize manipulation, attribute a manipulation method, or prove that an image is fake. No detection threshold is derived from them.

---

## 5. Explicit model catalog and factory (new)

**Status: `IMPLEMENTED AND TESTED`**

`core/models/catalog.py` introduces two deliberate layers:

1. `VISUAL_ARCHITECTURES` preserves the Phase 3A catalog verbatim, including the `xception_style` entry marked `NOT IMPLEMENTED`, so earlier tests and reports remain accurate.
2. `VISUAL_MODEL_SPECS` is the Phase 3B catalog with explicit `model_id`, `version`, implementation status, kind, input/output contracts, pretrained policy and claim boundary.

Registered IDs:

| ID | Version | Kind | Status |
|---|---|---|---|
| `efficientnet_b0_v1` | `1.0.0` | classifier | `IMPLEMENTED AND TESTED` |
| `xception_v1` | `1.0.0` | classifier | `IMPLEMENTED AND TESTED` |
| `frequency_features_v1` | `1.0.0` | feature extractor | `IMPLEMENTED AND TESTED` |
| `spatial_artifact_features_v1` | `1.0.0` | feature extractor | `IMPLEMENTED AND TESTED` |
| `vision_transformer_v1` | `0.0.0` | unavailable | `NOT IMPLEMENTED` |

`build_visual_model` checks the catalog before constructing a config, so unknown IDs, `NOT IMPLEMENTED` entries and feature extractors all raise `UnsupportedArchitectureError` with distinct messages. Version mismatches are rejected. Feature extractors must be called through `extract_frequency_features` / `extract_spatial_artifact_features`, not the classifier factory.

`visual_architecture_report()` and `visual_model_catalog_report()` return deterministic JSON-safe snapshots stating that the catalog is a software-availability record, not a benchmark and not research-validated.

---

## 6. Deferred architectures

**Status: `NOT IMPLEMENTED`**

- Vision Transformer: no model, no weights and no research result. Global-context training would require an authorised, leakage-safe, sufficiently large dataset that does not exist here.
- Validated frequency/artifact fusion branch: extractors exist, but no trained or evaluated fusion model exists.
- Audio, temporal and multimodal detection remain as documented in Phase 3A; Phase 3B does not change their status.

---

## 7. Verification and boundaries

Phase 3B was verified with deterministic in-memory tensors and the full synthetic test suite. See `docs/PHASE_3B_IMPLEMENTATION_REPORT.md` for exact commands and results.

No dataset was downloaded, no licence was accepted, no pretrained weights were fetched, no real-data training was run, and no research metric was produced. All feature outputs are descriptors, and all classifier outputs are untrained logits unless a separately approved local checkpoint is supplied by the caller.
