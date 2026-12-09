# Phase 3H.3 — Localization Model Protocol

**Status:** IMPLEMENTED AND TESTED (software protocol only)  
**Date:** 2026-12-09

## 1. Purpose

Define the software protocol for constructing, configuring and running the Phase 3H.3 temporal localization head over Phase 3H.2 temporal encoders. This protocol supports future authorized experiments; it does not authorize training and makes no performance claim.

## 2. Model Roles

| Component | Role | Identifier |
|---|---|---|
| Temporal Transformer Encoder | Primary temporal encoder (Phase 3H.2) | `temporal_transformer_v1` |
| GRU temporal baseline | Lightweight encoder (Phase 3H.2) | `temporal_gru_v1` |
| Localization head | Per-frame suspicious-evidence scoring | `temporal_localizer_v1` |

The head is architecture only: no pretrained weights are bundled, downloaded or required. Its parameters are randomly initialized unless a caller explicitly loads an authorized local checkpoint in the future.

## 3. Input Protocol

### Feature sequences
- Shape: `(B, T, F)` for the localizer; `F` must match the encoder feature dimension.
- `T >= 1` and `T <= max_sequence_length` of the encoder and head.
- Floating-point tensors only; integer dtypes, NaN and infinity are rejected.
- The encoder performs sequence validation; the head independently validates the temporal embeddings it receives.

### Masks / lengths
- `mask`: boolean `(B, T)`, `True` for valid frames; at least one valid frame per sequence.
- `lengths`: integer `(B,)`, values in `[1, T]`.
- `mask` and `lengths` are mutually exclusive; both are optional when every position is valid.

### Clip metadata (inference interface)
- `clip_id`, `video_id`/`source_video_id`, `frame_indices`, `timestamps_seconds` come from a Phase 3H.1 `VideoClip` or explicit arguments (explicit arguments take precedence).
- Frame indices and timestamps must match the sequence length `T`.
- Metadata is preserved in output; missing timestamps are `None`, never invented.

## 4. Output Protocol

`TemporalLocalizationOutput`:
- `frame_logits`: `(B, T, 1)` raw logits, zero at invalid positions.
- `frame_scores`: `(B, T, 1)` sigmoid values recorded as uncalibrated scores.
- `valid_frame_mask`: `(B, T)` boolean.
- `clip_logits`: `(B, 1)` from the unchanged Phase 3H.2 classifier, or `None` when the head is used standalone.

Semantics:
- Higher frame logit means stronger FAKE-related evidence.
- Raw logits and sigmoid scores are **not** calibrated probabilities.
- The output is called a score, never a confidence.
- Attention weights are not localization outputs.

`TemporalLocalizationResult` (inference interface, `core/temporal/localization.py`):
- status, clip/video identifiers, frame indices, timestamps, sequence mask;
- per-position raw logits and uncalibrated scores (`None` at padded positions);
- unchanged clip logit and uncalibrated clip score;
- decoded suspicious segments;
- model identity/version/configuration and decoder configuration;
- structured `error` text.

Statuses: `SUCCESS`, `NOT_SUPPORTED`, `INVALID_INPUT`, `ERROR`. Non-SUCCESS results carry no frame logits, scores, segments or clip predictions.

## 5. Inference Procedure

`run_temporal_localization_inference(model, features, ...)`:

1. If no model is available, return `NOT_SUPPORTED` with no prediction.
2. Validate that the model is a tensor input and shaped `(T, F)` or `(B, T, F)` with `B == 1`.
3. If the model does not expose `localize`, return `NOT_SUPPORTED`.
4. Validate frame-index and timestamp lengths against `T`.
5. Put the model in eval mode and run under `torch.inference_mode()`.
6. Run `localize`, validate output shapes `(1, T, 1)` and mask `(1, T)`.
7. Preserve only valid-position values; padded positions are `None`.
8. Decode segments deterministically.
9. Return `SUCCESS` with preserved metadata.

## 6. Configuration Protocol

`TemporalLocalizationConfig`: `model_id`, `version`, `embedding_dim`, `hidden_dim`, `dropout`, `max_sequence_length`. All dimensions are positive integers, dropout is in `[0, 1)`, and identity strings are non-empty.

`build_temporal_localizer` infers `embedding_dim` from the encoder when possible:
- Transformer: `hidden_dim`.
- GRU: `hidden_dim * (2 if bidirectional else 1)`.

An explicit mismatch between head dimension and encoder embedding width raises `TemporalLocalizationError` at `localize` time.

## 7. Checkpoint Protocol

- No automatic downloads; no URL is accepted as a weight source.
- No localization checkpoint is bundled in this repository.
- A future authorized checkpoint must be an explicit local file, loaded through the existing safe checkpoint utilities (`core.checkpoint` / `load_pretrained_weights_safely`) with architecture compatibility validated before use.
- Protected checkpoints (`best_model.pth`, `training/model.pth`) are never modified.

## 8. Evidence Protocol

- `temporal_localization_evidence(result)` maps decoded segments into existing `EvidenceItem` objects.
- The canonical `indicdeepguard_forensic_evidence_v1` schema is unchanged.
- Segments are evidence of model output, not forensic conclusions.
- No timestamp, interval or frame index is fabricated: values come from the clip metadata or explicit caller arguments.
- Single-frame segments do not populate `interval`, because the existing contract requires `start < end`.

## 9. Reproducibility and Resource Controls

- Deterministic point-wise head and deterministic decoder for identical inputs.
- CPU-compatible; no GPU required.
- Configurable hidden dimension, dropout, maximum sequence length, decoder threshold and filters.
- Default configurations are small and are not presented as validated.

## 10. Error Handling

| Condition | Behavior |
|---|---|
| Missing model | `NOT_SUPPORTED`, no prediction |
| Model without localization head | `NOT_SUPPORTED` |
| Bad feature shape/type, batch > 1, metadata mismatch | `INVALID_INPUT` with error text |
| All-padding / empty sequence | `INVALID_INPUT` (raised by encoder/head) |
| NaN/Inf embeddings or logits | `INVALID_INPUT` |
| Unexpected runtime failure | `ERROR` (defensive) |

## 11. Future Work (Not Implemented)

- Authorized training/fine-tuning of the localization head.
- Real-data temporal annotation and evaluation.
- Calibration of frame scores.
- Temporal localization in the production API and canonical evidence schema.
- Multimodal fusion and audio localization.
