# Phase 3H.4 — Video Analysis Protocol

**Status:** IMPLEMENTED AND TESTED (software integration only)  
**Date:** 2026-12-09

## 1. Purpose

Define the software protocol for one end-to-end video forensic analysis pass in `pipelines/video_forensic_pipeline.py`. It supports software integration and future authorized work; it does not authorize training and makes no detection-performance claim.

## 2. Entry Point

`analyze_video(path, *, spatial_backbone=None, temporal_encoder_id="temporal_transformer_v1", localization_model=None, checkpoints=None, sampling=FrameSamplingConfig(), frame_preprocessing=FramePreprocessingConfig(), clip_length=8, stride=8, max_clips=None, decoder_config=None, limits=None, device=None) -> VideoForensicAnalysisResult`

All parameters are explicit and validated. Invalid configuration raises `VideoAnalysisError` before any processing.

## 3. Stage Protocol

1. **Ingestion** (`core.video.preprocess_video`): read-only validation, metadata, deterministic sampling, frame decoding, preprocessing and clip construction.
2. **Model initialization**: spatial backbone (injected or default EfficientNet-B0 architecture with random weights), optional strict local checkpoint loads, temporal encoder, localization head.
3. **Per-clip feature extraction**: `(T, 3, H, W)` -> `(1, T, 3, H, W)` -> `SpatialFeatureExtractor` -> `(1, T, D)`.
4. **Per-clip inference** (`core.temporal.run_temporal_localization_inference`): unchanged clip classification, frame localization, mask handling and segment decoding.
5. **Evidence conversion** (`core.temporal.temporal_localization_evidence`): existing `EvidenceItem` objects only.
6. **Report assembly**: internal `VideoForensicAnalysisResult` with schema `indicdeepguard_video_forensic_analysis_v1`.

A stage failure never fabricates a classification. Upstream metadata is preserved when downstream stages fail.

## 4. Model Readiness Protocol

Each model role (`spatial_backbone`, `temporal_encoder`, `localization_head`) records:

- `architecture_available`: the architecture class exists;
- `instantiated`: a module object was built;
- `checkpoint_path`: explicit local path or `None`;
- `checkpoint_loaded`: strict load succeeded;
- `readiness`: `EXPERIMENTAL_UNTRAINED` or `LOCAL_CHECKPOINT_LOADED`;
- `trained_claim` / `validated_claim`: always `False` in this phase.

These states are not interchangeable. A checkpoint being present does not prove a model was trained, and a loaded checkpoint is not a validated detector.

## 5. Checkpoint Protocol

- Checkpoints are only read from an explicit local path. A URL string is treated as a (missing) local path and is never fetched.
- Allowed roles: `spatial_backbone`, `temporal_encoder`, `localization_head`. Unknown roles are rejected.
- Loading uses `core.checkpoint.load_safely` through `load_pretrained_weights_safely` / `load_backbone_checkpoint` with strict state-dict validation.
- A requested checkpoint that is missing or incompatible blocks the analysis. There is no fallback to random weights.
- No checkpoint is written or modified.
- `best_model.pth` and `training/model.pth` are protected and are not used by any test.

## 6. Result Protocol

`VideoForensicAnalysisResult` carries:
- validation result and metadata (video id, hash, duration, dimensions, fps, frame count, codec, audio availability, metadata status);
- sampling payload (config, sampled indices/timestamps, failures, clip count);
- preprocessing payload (config and hash);
- per-clip `ClipAnalysisRecord` with the Phase 3H.1 `VideoClip` and its Phase 3H.3 `TemporalLocalizationResult`;
- aggregated segments;
- deduplicated `EvidenceItem` evidence;
- model readiness records;
- decoder configuration;
- warnings and structured errors;
- explicit claim boundary.

Statuses:
- `SUCCESS`: every selected clip was analyzed with no errors.
- `PARTIAL`: at least one clip was analyzed and at least one stage error occurred (including upstream frame-decode failures).
- `BLOCKED`: no clip could be analyzed; no classification, segment or evidence is returned.

There is no status that implies the video is authentic. A `SUCCESS` with no suspicious segments only means no decoded segment exceeded the configured threshold.

## 7. Error Protocol

Structured error entries contain `stage`, `error_type`, `error` and `clip_id` (or `None`). Stages include `video_ingestion`, `frame_decoding`, `clip_assembly`, `model_initialization`, `spatial_feature_extraction`, `temporal_localization` and `evidence_conversion`.

| Condition | Outcome |
|---|---|
| Missing/empty/corrupted/unsupported/limit-exceeded video | BLOCKED with ingestion error |
| Empty sampling output | BLOCKED with `empty_sampling` |
| Partial frame decode failures | PARTIAL with `frame_decoding` errors |
| Missing/incompatible/URL checkpoint | BLOCKED with `model_initialization` error, no fallback |
| Localization model lacks `localize` | BLOCKED with `model_initialization` error |
| Feature extraction failure | Per-clip error; BLOCKED when no clip succeeds |
| Temporal/localization failure | Per-clip structured error; BLOCKED when no clip succeeds |
| Segment decoding failure | Per-clip structured error |
| Evidence conversion failure | PARTIAL; internal localization result preserved |

## 8. Determinism and Reproducibility

- Deterministic sampling (`plan_frame_indices`) and deterministic decoder.
- Models run in eval mode under `torch.inference_mode()`.
- Identical inputs, models and configuration produce identical serialized results.
- All configuration (sampling, preprocessing, decoder, model identities, checkpoint paths) is recorded in the result.

## 9. Resource Protocol

- Respects `VideoLimits` from environment-backed settings: maximum bytes, duration, sampled frames per pass, allowed extensions and minimum frame size.
- Only sampled frames are decoded; clips are processed sequentially; no concurrency is introduced.
- Per-frame tensors default to `(3, 128, 128)`; temporal models default to small CPU-compatible configurations.
- `max_clips` optionally bounds a pass; truncation is reported as a warning.
- Memory grows with `sampled frames × (3 × H × W)` plus per-clip temporal tensors, all bounded by the existing limits.

## 10. Evidence Protocol

- Only existing `EvidenceItem` objects are produced; `indicdeepguard_forensic_evidence_v1` is unchanged.
- Segment evidence preserves original frame indices and timestamps and the localization provenance.
- Duplicate limitation items are removed across clips.
- No unit-bounded `score` is emitted, because it would be misread as calibrated confidence.
- Full frame-level detail stays in the internal result object.
- Attention weights are not converted into evidence.

## 11. Determinism of Claims

The protocol never maps a working pipeline to a validated detector. Untrained outputs are `EXPERIMENTAL_UNTRAINED`; probabilities are uncalibrated; no accuracy, generalization or fairness claim is made.
