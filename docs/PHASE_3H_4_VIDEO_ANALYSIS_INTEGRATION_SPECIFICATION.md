# Phase 3H.4 — Video Analysis Integration Specification

**Status:** IMPLEMENTED AND TESTED (software integration only)  
**Date:** 2026-12-09  
**Repository:** `/home/saharsha/ip-2/Deepfake_detection_model`

## 1. Purpose

Phase 3H.4 connects the existing video ingestion (3H.1), temporal modeling (3H.2), temporal localization (3H.3) and forensic evidence (3E/3F) components into one end-to-end internal video analysis workflow:

```
Video input
  -> validation and metadata            (core.video.validate_video)
  -> deterministic frame sampling       (core.temporal.sampling)
  -> frame decoding and preprocessing   (core.video.preprocess_video)
  -> clip construction                  (core.video.build_clips)
  -> spatial feature extraction         (core.models.feature_extraction)
  -> temporal encoder                   (core.models.temporal)
  -> clip-level classification          (unchanged encoder head)
  -> frame-level localization           (core.models.localization)
  -> suspicious segment decoding        (core.temporal.segments)
  -> forensic evidence aggregation      (core.temporal.localization adapter)
  -> structured video forensic report   (this module)
```

It introduces no new model architecture and no new evidence schema. It is software integration only: no training, no real-data evaluation, no accuracy or calibration claim.

## 2. Implementation Plan

1. Add `pipelines/video_forensic_pipeline.py` with `analyze_video(...)`, typed result structures and model-readiness records.
2. Reuse `core.video.preprocess_video` for the whole ingestion stage instead of re-implementing decoding, sampling or clip construction.
3. Reuse `SpatialFeatureExtractor` and `TemporalLocalizationModel`; allow explicit model injection for tests and future work, with explicit readiness records.
4. Support optional strict local checkpoint loading through the existing safe loaders; never fall back to random weights when a checkpoint is requested.
5. Aggregate per-clip `TemporalLocalizationResult` objects, decode segments per clip and deduplicate evidence from the existing adapter.
6. Keep `/analyze` and all existing response contracts unchanged; document the future video endpoint contract separately.
7. Add `tests/test_phase3h_4.py` with synthetic videos and tensors only, plus regressions.
8. Document the specification, protocol, API compatibility and implementation report.

## 3. Reused Components (No Duplication)

| Stage | Existing component |
|---|---|
| Validation, metadata, sampling, decoding, preprocessing, clips | `core.video.preprocess_video`, `VideoLimits`, `FramePreprocessingConfig` |
| Spatial features | `core.models.feature_extraction.SpatialFeatureExtractor` / `build_spatial_feature_extractor` |
| Temporal encoder and clip classifier | `core.models.temporal.TemporalTransformerDetector`, `TemporalGRUDetector` |
| Localization head | `core.models.localization.TemporalLocalizationModel` / `build_temporal_localizer` |
| Clip inference, masking, decoding, evidence adapter | `core.temporal.localization.run_temporal_localization_inference` |
| Segment structure and decoder | `core.temporal.segments` |
| Evidence items | `core.interfaces.contracts.EvidenceItem` |
| Safe checkpoint loading | `core.checkpoint.load_safely`, `core.models.catalog.load_pretrained_weights_safely` |

## 4. Orchestration Service

Entry point: `pipelines.video_forensic_pipeline.analyze_video(path, ...)`.

Parameters (explicit, validated):
- `spatial_backbone: nn.Module | None` — default `DeepfakeModel(pretrained=False)` (EfficientNet-B0 architecture, random weights).
- `temporal_encoder_id: str` — `temporal_transformer_v1` (default) or `temporal_gru_v1`.
- `localization_model: nn.Module | None` — must expose `localize`; default built from the encoder.
- `checkpoints: Mapping[str, str | Path] | None` — allowed roles `spatial_backbone`, `temporal_encoder`, `localization_head`.
- `sampling`, `frame_preprocessing`, `clip_length`, `stride`, `max_clips`.
- `decoder_config: SegmentDecoderConfig | None`.
- `limits: VideoLimits | None` — defaults to environment-backed settings.
- `device: torch.device | str | None` — CPU by default.

Behavior:
- Never substitutes one model for another.
- Never loads a URL as a checkpoint.
- Preserves video metadata, sampling parameters, clip identifiers/boundaries, frame indices, timestamps, sequence masks and decoder configuration.

## 5. Model Readiness

Readiness is recorded per model role and is never collapsed into a single boolean:

| Field | Meaning |
|---|---|
| `architecture_available` | The architecture class exists in this checkout |
| `instantiated` | A model object was constructed |
| `checkpoint_path` | Explicit local path supplied by the caller, or None |
| `checkpoint_loaded` | The strict local load succeeded |
| `readiness` | `EXPERIMENTAL_UNTRAINED` or `LOCAL_CHECKPOINT_LOADED` |
| `trained_claim` | Always `False` in this phase |
| `validated_claim` | Always `False` in this phase |

A checkpoint being present is not evidence that a model is trained or validated. Untrained model outputs are marked `EXPERIMENTAL_UNTRAINED` and are not research predictions.

## 6. Result Contract

`VideoForensicAnalysisResult` (internal, schema `indicdeepguard_video_forensic_analysis_v1`) preserves:
- validation status and metadata (video id, hash, duration, dimensions, fps, frame count, codec, audio availability, metadata status);
- sampling strategy and parameters, preprocessing configuration, clip identifiers and boundaries;
- per-clip `TemporalLocalizationResult` objects (frame indices, timestamps, sequence masks, frame logits, uncalibrated scores, clip logit, uncalibrated clip score, segments, decoder config);
- aggregated segments and existing `EvidenceItem` evidence;
- model readiness records;
- structured warnings and errors;
- claim boundary.

Statuses: `SUCCESS` (all clips analyzed), `PARTIAL` (some clips analyzed, some failed), `BLOCKED` (no clip could be analyzed). A SUCCESS with no suspicious segments is not proof of authenticity.

Unavailable metadata stays `None`; explicit zeros observed by the decoder are preserved; no value is inferred from a file name.

## 7. Evidence Integration

- Existing `EvidenceItem` structure only; `indicdeepguard_forensic_evidence_v1` is unchanged.
- Segment evidence keeps original frame indices and timestamps; one limitation item is deduplicated across clips.
- No `score` field is emitted, because the unit-bounded existing field would read as calibrated confidence.
- Full per-frame detail that the canonical schema cannot represent stays in the internal result object.
- Attention weights are never reinterpreted as forensic evidence.

## 8. Error Handling and Partial Results

Structured errors carry `stage`, `error_type` and `error`. Handled conditions include missing/empty/corrupted/unsupported inputs, resource limits, decode failures, empty sampling, invalid clips, feature extraction failure, checkpoint problems, temporal/localization failures, segment decoding failure and evidence conversion failure.

Rules:
- Upstream metadata is preserved when downstream stages fail.
- A failed model inference never yields a FAKE/REAL classification.
- Exceptions are not converted into predictions.
- Catches are limited to documented stage boundaries.

## 9. API Integration Decision

The existing `/analyze` endpoint is image-only (`validate_upload` rejects non-image extensions) and its `AnalyzeResponse` schema has no video fields. No compatible existing endpoint exists, and exposing untrained temporal outputs as production predictions is forbidden. Therefore:

- Phase 3H.4 adds **no API endpoint and no response-schema change**.
- The internal service is implemented and tested.
- A future endpoint contract is documented in `docs/PHASE_3H_4_API_INTEGRATION_AND_COMPATIBILITY.md`.

## 10. Resource Limits

Respects existing `Settings`/`VideoLimits`: maximum video bytes, duration, sampled frames per pass, allowed extensions and minimum frame dimensions. Sampling is capped by `max_frames_per_pass`; clips are processed one at a time; only sampled frames are decoded. No concurrency is added. Frame tensors are `(3, 128, 128)` per frame by default, and temporal models are small CPU-compatible configurations.

## 11. Testing

`tests/test_phase3h_4.py` uses tiny generated videos and a tiny local backbone:
- end-to-end orchestration with Transformer and GRU localizers;
- determinism, frame/timestamp preservation, clip boundaries, evidence adapter, report serialization;
- model readiness: untrained, local checkpoint loaded, missing checkpoint, incompatible checkpoint, no fallback, checkpoint unmodified;
- failure paths: missing video, corrupted video, unsupported extension, invalid metadata, empty sampling, decode failure, feature extraction failure, temporal failure, localization failure, segment decoding failure, evidence conversion failure;
- compatibility regressions for 3H.1, 3H.2, 3H.3, 3E, image pipeline, catalog/capabilities, API schema and canonical evidence.

Synthetic fixtures are software tests, never research data.

## 12. Security and Governance

- No dataset registry or governance state changes.
- No accounts, terms, external services or downloads.
- No protected checkpoint use in tests, no checkpoint writes.
- No filesystem paths or secrets exposed through an API (no API change).
- Untrained outputs are never presented as production predictions.

## 13. Known Limitations

- No trained temporal or localization weights are used by default; outputs are `EXPERIMENTAL_UNTRAINED`.
- No ground-truth temporal annotations, no localization metric and no calibration.
- Clip classification and localization inherit the 3H.2/3H.3 limitations.
- No production API integration.
- Real-data validation remains BLOCKED pending authorized data, provenance, consent, splits and scoped approval.

## 14. Future Real-Data Validation

Requires authorized video data with frame-level or segment-level annotations, recorded provenance, licences/consent, identity-grouped splits, a protected evaluation protocol, calibration, and explicit scoped approval. Integration success does not establish model accuracy.
