# Phase 3H.1 — Video Preprocessing Specification

**Verification date:** 2026-12-01  
**Status:** IMPLEMENTED AND TESTED for the Phase 3H.1 ingestion subsystem; BLOCKED for real-data use (no authorized local video was available or supplied).

This specification defines the read-only video ingestion, deterministic frame sampling, frame preprocessing and temporal clip construction subsystem. No trained temporal detector exists or is claimed in this phase.

---

## 1. Scope and boundary

Phase 3H.1 delivers the foundation that later temporal models will consume. It does not implement a temporal deepfake detector, does not evaluate one and does not produce temporal predictions.

The subsystem never downloads data, accepts terms, contacts owners, trains, fine-tunes, evaluates on real data, or writes protected artifacts.

---

## 2. Module responsibilities

| Module | Responsibility |
|---|---|
| `core/video/metadata.py` | Video validation statuses and error categories, configurable limits, structured `VideoMetadata`, read-only metadata extraction. |
| `core/video/frames.py` | Typed `ExtractedFrame` representation with provenance (source video, source hash, sampling/preprocessing config hashes). |
| `core/video/preprocessing.py` | `FramePreprocessingConfig`, `resize_frame`, `preprocess_frame`, `preprocess_frames`. |
| `core/video/clips.py` | `VideoClip`, `build_clips`, clip grouping with length/stride and incomplete-final-clip handling. |
| `core/video/result.py` | `VideoPreprocessingResult`, `preprocess_video` orchestration. |
| `core/temporal/sampling.py` | Sampling policy reuse: `FrameSamplingConfig`, `plan_frame_indices`, `timestamp_seconds`. |
| `core/preprocessing.py` | Centralized visual transform reuse: RGB conversion, resize, normalization, tensor contract. |
| `core/video/__init__.py` | Phase 3H.1 public surface. |

Separation of concerns: media decoding/validation (metadata), sampling policy, frame preprocessing, temporal clip construction, future temporal inference.

---

## 3. Video input validation

`validate_video(path, *, limits)` returns a `VideoValidationResult` with a closed-set status and structured errors.

Status vocabulary: `VALID`, `MISSING`, `EMPTY`, `CORRUPTED`, `UNSUPPORTED_FORMAT`, `UNSUPPORTED_CODEC`, `LIMITS_EXCEEDED`, `DECODE_FAILED`, `INVALID`.

| Category | Trigger |
|---|---|
| `MISSING` | Path is not a file. |
| `UNSUPPORTED_FORMAT` | Extension outside the configurable allow-list. |
| `LIMITS_EXCEEDED` | File size, duration or frame dimensions exceed configurable limits. |
| `EMPTY` | File size is zero. |
| `CORRUPTED` | OpenCV cannot open the container. |
| `DECODE_FAILED` | Opened stream lacks usable frame metadata (fps/frame count). |

Resource limits are configurable via `VideoLimits` and environment-backed settings (`INDICDEEPGUARD_MAX_VIDEO_BYTES`, `INDICDEEPGUARD_MAX_VIDEO_DURATION_SECONDS`, `INDICDEEPGUARD_MIN_VIDEO_FRAME_WIDTH/HEIGHT`, `INDICDEEPGUARD_MAX_VIDEO_FRAMES_PER_PASS`, `INDICDEEPGUARD_ALLOWED_VIDEO_EXTENSIONS`).

---

## 4. Video metadata

`VideoMetadata` records: `video_id`, `path`, `duration_seconds`, `width`, `height`, `fps`, `frame_count`, `codec`, `pixel_format`, `audio_stream_present`, `container_format`, `file_size_bytes`, `source_sha256`, `status`.

Unavailable fields are `None`; explicit observed values are reported. `status` is `EXTRACTED` or `UNAVAILABLE`.

---

## 5. Deterministic frame sampling

Sampling policy reuses `core.temporal.sampling`: strategies `uniform` and `every_n_frames`; `plan_frame_indices(frame_count, config)`; `timestamp_seconds(frame_index, fps)`.

---

## 6. Frame preprocessing

`FramePreprocessingConfig` (image size, aspect-ratio preservation, interpolation) drives `resize_frame` and `preprocess_frame`, which reuse the centralized transform (`core.preprocessing.build_eval_transform`) for RGB conversion, resize, normalization and tensor conversion.

Default frame tensor contract: `(1, 3, 128, 128)` float tensor, ImageNet normalization — the established EfficientNet-B0/Xception input contract.

---

## 7. Clip construction

`build_clips(frames, ...)` groups ordered `(frame_index, timestamp_seconds)` pairs into clips with configurable `clip_length` and `stride`. Final windows shorter than `clip_length` are emitted with `complete=False`; no silent padding or duplication.

---

## 8. Public interface

`core.video.preprocess_video(path, *, sampling, frame_preprocessing, clip_length, stride, limits) -> VideoPreprocessingResult`.

---

## 9. Explicitly unsupported capabilities

- No temporal detector, temporal aggregation model or temporal inference.
- Segment-based sampling interface planned for future temporal models but not implemented in this phase.
- Codec/pixel-format/audio/container fields are best-effort and may be `None`.
- Exact temporal precision is not guaranteed by the underlying decoder.

---

## 10. Status boundary

- Ingestion subsystem: `IMPLEMENTED AND TESTED`.
- Real-video training/evaluation: `BLOCKED`.
