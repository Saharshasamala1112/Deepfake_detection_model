# Phase 3H.3 — Temporal Localization Architecture Specification

**Status:** IMPLEMENTED AND TESTED (software architecture only)  
**Date:** 2026-12-09  
**Repository:** `/home/saharsha/ip-2/Deepfake_detection_model`

## 1. Purpose

Phase 3H.3 adds temporal localization and suspicious-segment identification on top of the Phase 3H.1 video ingestion and Phase 3H.2 temporal classification architecture. It produces per-frame localization logits over a sampled clip and decodes them into reproducible suspicious temporal intervals over original video frame indices and timestamps.

This phase implements software architecture and deterministic decoding. It does **not** establish localization accuracy, calibration, generalization or forensic validity. No authorized temporal annotations were used, no localization model was trained, and no real-data localization accuracy was measured.

Phase 3E visual localization is a separate concern: it operates on 2-D masks in original image pixel space. Phase 3H.3 operates on the temporal axis of a video clip. The two are not conflated.

## 2. Scope

Implemented:
- Position-wise temporal localization head over Phase 3H.2 temporal embeddings.
- Localization wrapper that keeps the existing clip-level classifier output unchanged.
- Compatibility with both the Temporal Transformer and the GRU encoders.
- Valid-frame masking, including padded-frame output suppression.
- Deterministic suspicious-segment decoder with threshold, minimum-frame, minimum-duration and gap-merging configuration.
- Structured localization result preserving clip/video identity, frame indices, timestamps, sequence mask, raw logits, uncalibrated scores and decoded segments.
- Additive adapter into the existing `EvidenceItem` contract without changing the canonical forensic evidence schema.
- Focused Phase 3H.3 tests and regressions against Phase 3H.1, 3H.2, 3E and existing model/inference behavior.

Not implemented / not claimed:
- Training or fine-tuning of the localization head.
- Real-data evaluation or measured localization quality.
- Calibrated localization probabilities or forensic certainty.
- Ground-truth temporal annotations.
- Temporal localization in the production API, frontend or canonical evidence schema.
- Audio localization or audio-video fusion.

## 3. Architecture and Data Flow

```
Video frames
  -> Phase 3H.1 ingestion/sampling (core/video, core/temporal/sampling)
  -> Phase 3H.2 spatial feature extraction (core/models/feature_extraction.py)
  -> Phase 3H.2 temporal encoder (core/models/temporal.py)
  -> per-frame temporal embeddings (B, T, D)
  -> Phase 3H.3 localization head (core/models/localization.py)
  -> per-frame localization logits (B, T, 1)
  -> valid-frame scores (uncalibrated sigmoid)
  -> Phase 3H.3 segment decoder (core/temporal/segments.py)
  -> structured temporal localization result (core/temporal/localization.py)
```

The clip-level classification path is parallel and unchanged: the Phase 3H.2 encoder still produces `(B, 1)` logits through its existing classifier. The localization wrapper delegates `forward` and `forward_features` to that encoder verbatim.

## 4. Model Components

### 4.1 Localization head

Module: `core/models/localization.py`, class `TemporalLocalizationHead`, config `TemporalLocalizationConfig`.

- Input: `(B, T, D)` temporal embeddings.
- Output: `(B, T, 1)` raw localization logits; higher means stronger FAKE-related evidence.
- Layers: LayerNorm(D), Linear(D -> hidden), GELU, Dropout, Linear(hidden -> 1).
- Every operation is position-wise along the temporal axis, so padded positions cannot influence valid positions. Padded outputs are additionally zeroed when a mask is supplied.
- Explicit validation: tensor type, floating dtype, three dimensions, positive batch and length, embedding-dimension match, maximum sequence length, finite values, boolean mask shape and at least one valid frame per sequence.

Config fields: `model_id="temporal_localizer_v1"`, `version="1.0.0"`, `embedding_dim`, `hidden_dim`, `dropout`, `max_sequence_length`.

### 4.2 Localization model wrapper

Class `TemporalLocalizationModel` pairs one Phase 3H.2 encoder with one head.

- `forward(x, mask, lengths)` and `forward_features(x, mask=..., lengths=..., return_attention=...)` delegate unchanged to the encoder.
- `localize(x, mask=..., lengths=...)` returns `TemporalLocalizationOutput` with `frame_logits`, `frame_scores`, `valid_frame_mask` and the encoder's unchanged `clip_logits`.
- The head's embedding dimension must match the encoder's temporal embedding width; a mismatch raises `TemporalLocalizationError`.
- `describe()` records localizer identity/version/config and encoder identity/config.

### 4.3 Factory

`build_temporal_localizer(encoder_model_id, encoder_config=..., localization_config=...)` builds the Phase 3H.2 encoder through the existing `build_temporal_model` factory and wraps it. When no localization config is supplied, `embedding_dim` is inferred from the encoder's `hidden_dim` (doubled for a bidirectional GRU).

## 5. Tensor Contracts

| Component | Input | Output |
|---|---|---|
| `TemporalLocalizationHead` | `(B, T, D)` embeddings, optional bool mask `(B, T)` | `(B, T, 1)` raw logits |
| `TemporalLocalizationModel.forward` | `(B, T, F)` + optional mask/lengths | `(B, 1)` clip logits (unchanged) |
| `TemporalLocalizationModel.localize` | `(B, T, F)` + optional mask/lengths | `TemporalLocalizationOutput` |
| `decode_suspicious_segments` | per-position logits `(T,)` or `(T,1)`, frame indices, optional timestamps/mask | `tuple[SuspiciousTemporalSegment, ...]` |

Semantics:
- Raw frame logits are **not** probabilities.
- `frame_scores` are sigmoid values and are **uncalibrated scores**, never "confidence".
- The clip-level logit keeps the project-wide convention: higher means FAKE.
- Attention weights are not localization outputs and are never used as such.

## 6. Masking and Variable-Length Behavior

- `mask` is a boolean `(B, T)` tensor, `True` for valid frames; `lengths` is an integer `(B,)` tensor. They are mutually exclusive.
- Empty sequences, all-padding rows, non-finite values and dimension mismatches are rejected by the encoder and/or head.
- Padded positions are zeroed in localization output and are ignored by decoding: they neither form nor break segments, and they never contribute to segment aggregation.
- Padding invariance is tested: valid-position outputs match between a short sequence and the same sequence padded with a mask.

## 7. Segment Decoding

Full protocol: `docs/PHASE_3H_3_SEGMENT_DECODING_PROTOCOL.md`.

Summary:
- Candidate frames are valid positions whose uncalibrated score is `>= score_threshold`.
- Candidates merge when at most `max_gap_positions` valid non-candidates lie between them.
- `min_frames` and `min_duration_seconds` filter decoded segments.
- Segments are chronological with deterministic `SEG_0000` identifiers.
- `start_frame_index`/`end_frame_index` are inclusive; `start_timestamp_seconds`/`end_timestamp_seconds` are the timestamps of the first/last included frames; `duration_seconds` is their difference (a span, `0.0` for one frame).

## 8. Evidence and Schema Compatibility

The canonical forensic evidence schema `indicdeepguard_forensic_evidence_v1` is **unchanged**. `core/forensics/report.py` was not modified.

The additive adapter `temporal_localization_evidence(result)` maps decoded segments into existing `EvidenceItem` objects:
- one `frame_timestamp` item per segment, carrying the start frame index and start timestamp, plus the existing `interval` field when two or more frames have known timestamps;
- one `limitation` item when any segment exists, stating that scores are uncalibrated and not validated.

No `score` is emitted because the existing field is unit-bounded and would be misread as calibrated confidence.

The localization result itself serializes under the new internal schema `indicdeepguard_temporal_localization_v1`. Fields that would need a future schema evolution are listed in section 10.

## 9. Integration Boundaries

- No public API endpoint, request/response schema or frontend change.
- No modification to `indicdeepguard_forensic_evidence_v1` or `indicdeepguard_localization_contract_v1`.
- No audio localization or multimodal fusion.
- No production forensic detection claim.
- The localizer is a model-level component; it is not registered as a production inference path.

Cleanest future integration path: a video analysis adapter that runs Phase 3H.1 ingestion, Phase 3H.2 feature extraction/encoding, Phase 3H.3 localization and decoding, then maps segments into `EvidenceItem` entries of the existing report. That requires an explicit product decision and new API schema review, so it is out of scope here.

## 10. Future Schema Evolution (Documented, Not Implemented)

The current `EvidenceItem` contract cannot express all temporal localization fields. A future schema evolution would need to add:
- an explicit localization kind (`temporal` vs `image_space`);
- an interval convention marker (inclusive frame timestamps vs half-open boundaries);
- raw logit and uncalibrated score fields that are clearly not confidence;
- decoder configuration/provenance for reproducibility;
- annotation provenance for ground-truth segments.

These are documented only; no schema was changed.

## 11. Limitations

- No trained localization weights exist; head parameters are randomly initialized architecture.
- No ground-truth temporal annotations were available or used.
- No localization accuracy, IoU, calibration or generalization was measured.
- Scores are uncalibrated and must not be presented as probabilities or forensic certainty.
- Decoder defaults are configuration values, not experimentally validated thresholds.
- The localizer is not wired into the production API.

## 12. Future Real-Data Requirements

Meaningful localization training or evaluation would require:
- authorized frame-level or temporal-segment annotations;
- recorded provenance, licences and consent where applicable;
- leakage-safe identity/source-video grouping for splits;
- a protected evaluation protocol and explicit scoped approval.

This phase does not attempt to obtain any of these.
