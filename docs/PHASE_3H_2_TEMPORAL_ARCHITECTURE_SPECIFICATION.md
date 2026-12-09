# Phase 3H.2 — Temporal Architecture Specification

**Status:** IMPLEMENTED AND TESTED (software architecture only)  
**Date:** 2026-12-02  
**Repository:** `/home/saharsha/ip-2/Deepfake_detection_model`

## 1. Purpose

Phase 3H.2 adds a modular temporal deepfake detection architecture that consumes sequences of video-frame features and produces clip-level manipulation logits. It extends the existing IndicDeepGuard architecture; it does not create an independent framework.

This phase implements architecture and software integration. It does **not** establish research performance, accuracy, calibration, or generalization.

## 2. Scope

Implemented:
- Spatial feature extraction interface over existing visual backbones (EfficientNet-B0, Xception-style) producing `(B, T, D)` embeddings.
- Temporal Transformer Encoder primary model.
- Lightweight GRU temporal baseline.
- Variable-length sequence handling with padding masks / lengths.
- Clip-level inference interface accepting validated feature sequences or Phase 3H.1 clip metadata, plus a per-clip batch interface.
- Model catalog/config registration using existing conventions.
- Focused Phase 3H.2 tests and regressions.

Not implemented / not claimed:
- Training or fine-tuning.
- Real-data experiments or held-out evaluation.
- Pretrained temporal weights.
- Temporal localization claims.
- Validated temporal detection performance.
- Forensic evidence schema changes.

## 3. Architecture

### 3.1 Spatial Feature Extraction

Module: `core/models/feature_extraction.py`

- `SpatialFeatureExtractorConfig`: `backbone_id`, `trainable` (default `False`), optional `expected_feature_dim`.
- `SpatialFeatureExtractor`: wraps an existing backbone, extracts pooled features (never classifier logits), returns `(B, T, D)`.
- Supported backbones: `DeepfakeModel` (EfficientNet-B0, D=1280 pooled) and `XceptionStyleDetector` (D=`output_channels`).
- Default frozen mode: backbone parameters `requires_grad=False`, backbone kept in eval mode.
- `build_spatial_feature_extractor(..., checkpoint_path=...)` optionally performs a strict load from an explicit existing local file via `load_backbone_checkpoint` / `load_pretrained_weights_safely`. A missing file raises `FileNotFoundError`; an incompatible state dict raises `CheckpointError` before weights are applied. No URL or automatic download path exists.

Contract:
- Input: `(B, T, C, H, W)`, C==3.
- Output: `(B, T, D)`.
- Errors: `FeatureExtractionError` for unsupported backbone/contract mismatch.

### 3.2 Temporal Transformer Encoder (Primary)

Module: `core/models/temporal.py`, class `TemporalTransformerDetector`, config `TemporalTransformerConfig`.

Components:
- Input projection (Identity if `feature_dim == hidden_dim`, else Linear).
- Deterministic sinusoidal positional encoding.
- `torch.nn.TransformerEncoder` with `batch_first=True`, `norm_first=True`, GELU, configurable heads/layers/FFN/dropout.
- LayerNorm + masked mean pooling over valid frames.
- Dropout + Linear classifier to one logit `(B, 1)`.

Config fields:
- `model_id="temporal_transformer_v1"`, `version="1.0.0"`
- `feature_dim`, `hidden_dim`, `num_heads`, `num_layers`, `feedforward_dim`, `dropout`, `max_sequence_length`
- `num_classes=1`, `pretrained=False`, `pretrained_weights_path=None`

Validation:
- `hidden_dim % num_heads == 0`
- dropout in `[0,1)`
- positive dims/lengths/layers
- pretrained requires explicit local path (no download)

### 3.3 GRU Baseline (Lightweight)

Module: `core/models/temporal.py`, class `TemporalGRUDetector`, config `TemporalGRUConfig`.

- Input projection, GRU (`batch_first=True`, packed padded sequence), LayerNorm, masked mean pooling, classifier to `(B,1)`.
- Configurable `hidden_dim`, `num_layers`, `bidirectional`, `dropout`, `max_sequence_length`.

## 4. Tensor Contracts

| Component | Input | Output |
|---|---|---|
| SpatialFeatureExtractor | `(B, T, 3, H, W)` | `(B, T, D)` |
| TemporalTransformerDetector | `(B, T, D)`, optional mask `(B,T)` or lengths `(B,)` | logits `(B, 1)` |
| TemporalGRUDetector | `(B, T, D)`, optional mask `(B,T)` or lengths `(B,)` | logits `(B, 1)` |
| forward_features | same as above | `TemporalModelOutput` (logits, temporal embeddings, pooled embedding, optional attention, valid mask) |

Classification semantics:
- One logit per clip: `(B, 1)`.
- Higher logit means FAKE.
- Sigmoid may be reported as `fake_probability` for software interface convenience; it is **not** a calibrated probability.

## 5. Variable-Length and Masking

- `mask`: boolean `(B, T)`, `True` = valid frame. All-false rows rejected.
- `lengths`: int `(B,)`, values in `[1, T]`. Converted to mask.
- Provide either `mask` or `lengths`, not both.
- Padded positions are masked in transformer (`src_key_padding_mask`) and zeroed before pooling.
- GRU uses packed padded sequences and masks before pooling.
- Empty sequences and invalid shapes/lengths raise `TemporalModelError`.

## 6. Temporal Evidence Contract

`core/temporal/inference.py` returns `TemporalClipInferenceResult` with:
- status, clip/video identifiers, frame indices, timestamps
- valid frame count
- per-item `sequence_mask` (`True` = valid frame) and `temporal_feature_dim`
- model id/version/config
- logit, sigmoid fake_probability (uncalibrated)
- optional temporal evidence (embedding shapes, valid mask, optional attention shape)

Two entry points share this contract:
- `run_temporal_clip_inference(model, features, ...)` runs exactly one clip and rejects `B > 1` with `INVALID_INPUT`, directing callers to the batch entry point.
- `run_temporal_batch_inference(model, features, ...)` runs a `(B, T, D)` batch and returns one `TemporalClipInferenceResult` per item, in input order, preserving per-clip metadata and masks. Metadata-length mismatches raise `TemporalInferenceError`.

Both models expose a uniform `forward_features(..., return_attention=...)` signature; the GRU accepts `return_attention` and returns `attention_weights=None` rather than raising.

Attention weights, when returned, are debugging/evidence artifacts only; they are **not** manipulation probabilities or forensic explanations.

The existing forensic evidence schema (`core/interfaces/contracts.py`) is unchanged.

## 7. Model Registry Integration

`VISUAL_MODEL_SPECS` adds:
- `temporal_transformer_v1` (`1.0.0`, `temporal_classifier`, IMPLEMENTED AND TESTED)
- `temporal_gru_v1` (`1.0.0`, `temporal_classifier`, IMPLEMENTED AND TESTED)

`build_visual_model` builds these through existing conventions, with explicit config validation and no automatic weight downloads. `config_from_mapping` supports both temporal model ids.

## 8. Limitations

- No trained temporal weights included.
- No real-data temporal evaluation performed.
- Attention is not a validated explanation.
- Clip-level inference does not perform localization.
- Temporal models are not wired into the production API as a validated detection path.