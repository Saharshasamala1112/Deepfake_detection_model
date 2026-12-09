# Phase 3H.2 — Temporal Model Protocol

**Status:** IMPLEMENTED AND TESTED (software protocol only)  
**Date:** 2026-12-02

## 1. Purpose

Define the software protocol for Phase 3H.2 temporal model construction, input validation, inference, and evidence handling. This protocol supports future authorized experiments; it does not authorize training or claim performance.

## 2. Model Selection

| Model | Role | Rationale |
|---|---|---|
| `temporal_transformer_v1` | Primary | Handles variable-length sequences, supports padding masks, exposes attention evidence, extensible for future localization/fusion. |
| `temporal_gru_v1` | Lightweight baseline | Low memory/CPU cost, simple sequence baseline for future ablation under authorization. |

Both produce `(B,1)` logits with higher=FAKE. No pretrained weights are bundled or downloaded.

## 3. Input Protocol

### Feature sequences
- Shape: `(B, T, D)` or `(T, D)` for single-clip inference.
- `D` must match model `feature_dim`.
- `T` must be `>=1` and `<= max_sequence_length`.
- Dtype: floating tensor; non-finite values should be treated as invalid by callers.

### Masks / lengths
- `mask`: `torch.bool`, shape `(B, T)`, `True` for valid frames. At least one valid frame per sequence.
- `lengths`: integer tensor shape `(B,)`, values in `[1, T]`.
- `mask` and `lengths` are mutually exclusive.

### Clip metadata (inference interface)
- `clip_id`, `video_id`/`source_video_id`, `frame_indices`, `timestamps_seconds`.
- Metadata is preserved in output; missing metadata is represented as `None`/empty, never invented.

## 4. Inference Protocol

Use `core.temporal.run_temporal_clip_inference` for one clip, or
`core.temporal.run_temporal_batch_inference` for a `(B, T, D)` batch.

Steps:
1. Validate model availability; if `None`, return `NOT_SUPPORTED` with no logit/probability (one result per clip in batch mode).
2. Validate feature shape/type; invalid inputs return `INVALID_INPUT`. Single-clip mode rejects `B > 1`.
3. Move model to eval mode and run under `torch.inference_mode()`.
4. Call `forward_features` when available to obtain logits, temporal embeddings, pooled embedding, valid mask, optional attention. Both models expose a uniform `return_attention` argument.
5. Validate output shape `(B,1)`.
6. Return `TemporalClipInferenceResult` with preserved metadata, per-item `sequence_mask`, `temporal_feature_dim`, and config.

Batch mode returns one result per item in input order and raises `TemporalInferenceError` when supplied `clips` / `frame_indices` / `timestamps_seconds` lengths do not match the batch size.

Statuses:
- `SUCCESS`: valid output produced.
- `NOT_SUPPORTED`: model unavailable.
- `INVALID_INPUT`: bad shape/mask/length/config.
- `ERROR`: unexpected runtime failure (defensive).

## 5. Checkpoint Protocol

- No automatic downloads.
- `pretrained=True` requires explicit existing local `pretrained_weights_path`.
- Loading uses existing safe checkpoint behavior (`core.checkpoint` / `load_pretrained_weights_safely`) where integrated through `build_visual_model`.
- `build_spatial_feature_extractor(..., checkpoint_path=...)` optionally performs the same strict load into an existing backend; the path must be an existing local file. A missing file raises `FileNotFoundError`; an incompatible state dict raises `CheckpointError` before weights are applied.
- Checkpoint metadata/architecture compatibility must be validated before use.
- Protected checkpoints must not be modified.

## 6. Temporal Evidence Protocol

Optional evidence may include:
- temporal embedding shape
- pooled embedding shape
- valid frame mask
- attention weights shape (if requested and available)

Rules:
- Attention weights are not manipulation probabilities.
- Evidence does not alter the forensic evidence schema.
- No fake temporal evidence is created by repeating/padding frames as valid.

## 7. Reproducibility and Resource Controls

- Deterministic sinusoidal positional encoding.
- CPU-compatible tests.
- Configurable batch size, clip length, embedding dim, heads, depth, dropout, max sequence length.
- No GPU requirement.
- No training loop or benchmark run in Phase 3H.2.

## 8. Future Work (Not Implemented)

- Authorized training/fine-tuning.
- Real-data evaluation.
- Temporal localization head.
- Multimodal fusion integration.
- Calibrated clip probabilities.