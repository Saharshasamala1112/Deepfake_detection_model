# Phase 3G.1 — Deterministic Video Frame Protocol

**Status:** software tooling `IMPLEMENTED AND TESTED`; real-data use `BLOCKED` without authorized media.  
**Implementation:** [`data_engineering/video_frames.py`](../data_engineering/video_frames.py) and the `ff-frames` CLI command.

This protocol reads already-authorized local videos and writes a small, explicit set of extracted frames to a separate versioned directory. It never modifies an original video, downloads data, invents labels or treats frames as independent identities.

---

## 1. Frozen configuration

`FrameExtractionConfig` is frozen and hashable. Its canonical JSON is SHA-256 hashed into `config_hash` and an output folder suffix.

| Field | Default | Meaning |
|---|---:|---|
| `schema_version` | `1.0` | Frame protocol schema. Unknown versions are rejected. |
| `version` | `faceforensics_frame_v1` | Opaque protocol version token. |
| `sampling` | `uniform` | Only supported sampling mode. Unknown modes are rejected. |
| `max_frames_per_video` | `8` | Upper bound on frames written per source video. Must be positive. |
| `start_fraction` | `0.0` | Inclusive start of the sampling window. |
| `end_fraction` | `1.0` | Exclusive upper bound of the sampling window. |
| `image_format` | `png` | `png`, `jpg` or `jpeg`. |
| `min_width` / `min_height` | `64` / `64` | Decoded frame dimensions below this are recorded as failures. |

`versioned_name()` returns `<version>_<config_hash[:12]>`, so any configuration change creates a different output namespace instead of silently overwriting a prior protocol.

The CLI writes the full configuration and hash to `frames_config.json`.

---

## 2. Selection algorithm

For a source video with `N` decodable frames:

1. If `N <= max_frames_per_video`, every frame index `0..N-1` is selected.
2. Otherwise, `start = round(N * start_fraction)` and `end = min(N - 1, round(N * end_fraction) - 1)`.
3. If the window has no more frames than the configured maximum, all indices in the window are selected.
4. Otherwise, `max_frames_per_video` indices are chosen by rounding equally spaced positions across the window, deduplicated and sorted.

Selection depends only on frozen metadata and frame count. It does not depend on wall-clock time, model state, GPU availability or directory iteration order.

---

## 3. Preconditions and safety checks

Before decoding, the extractor:

- strictly validates every input manifest record against schema `1.0`;
- resolves `file_path` against the explicit `--base-dir` or manifest directory;
- refuses an output directory that equals or contains any source media path;
- verifies the source video exists and is marked `modality: video`;
- recomputes the source SHA-256 and rejects a mismatch against the manifest;
- opens the video with OpenCV and rejects missing FPS or frame count;
- creates the versioned output directory only after these checks.

Original videos are opened read-only. Masks and metadata files are not touched.

---

## 4. Frame writing and verification

For every selected index, the extractor seeks to that frame, decodes it and checks:

- exactly three image channels;
- width and height meet the configured minimum;
- the destination file does not already exist unless `--force` was supplied;
- OpenCV writes the frame successfully;
- the written image can be read back with the same dimensions.

A frame that fails any check is recorded in `failures` and is not added to `frame_manifest.jsonl`. A re-run against an existing versioned output without `--force` is blocked rather than silently replacing files.

---

## 5. Timestamp recording

Each frame record stores:

- `frame_index`: the absolute zero-based decoded frame index;
- `requested_frame_index`: the selected index, retained for audit clarity;
- `timestamp_seconds`: rounded to six decimal places;
- `timestamp_source`: `video_capture_msec` when OpenCV reports a positive position, otherwise `frame_index_over_fps`;
- `source_video_fps`: rounded to six decimal places;
- `source_frame_count`;
- `source_duration_seconds`: derived from frame count / FPS, not trusted as a container-level proof;
- `seek_position_delta`: reported decoder position minus the requested index.

The fallback timestamp is a deterministic estimate, not a guaranteed container presentation timestamp. No claim is made about exact PTS/B-frame ordering.

---

## 6. Provenance inherited by every frame

Each frame record is a valid manifest schema `1.0` record with:

- the source video's `label`, `manipulation_type`, `dataset_source`, `identity_id`, `speaker_id`, `language`, `dialect`, `license`, `consent_status`, `collection_source`, `original_source_id` and `split_group`;
- a new SHA-256 of the extracted image;
- a deterministic opaque `sample_id`;
- `metadata.label_source = inherited_from_annotated_source_video`;
- `metadata.source_sample_id`, `source_file_path` and `source_file_hash`;
- `metadata.source_video_id` copied from the source video's explicit grouping metadata;
- `metadata.frame_config_hash`, `frame_sampling`, `frame_version` and `frame_dimensions`.

Frames are **derivatives of one source video**. They are not independent samples, identities, consent records or annotations. Using video frames and frames from the same source video in different splits would be leakage; the split tooling groups by `source_video_id` to prevent this.

---

## 7. Reports

`frame_report.json` records:

```text
status, schema_version, config, config_hash, versioned_output_dir,
output_base_dir, video_count, frame_count, failure_count, failures,
claim_boundary
```

Status values:

| Status | Meaning |
|---|---|
| `COMPLETED` | Every selected frame was written and verified. |
| `COMPLETED_WITH_FAILURES` | At least one frame was written and at least one failure was recorded. |
| `BLOCKED` | No frame was written, or a precondition failed. |

`frame_manifest.jsonl` is written only when at least one frame record exists. It must never be treated as an independent dataset.

---

## 8. Verification performed in Phase 3G.1

Using locally generated synthetic videos only:

- two runs with the same frozen config produced identical frame hashes for every `(source_sample_id, frame_index)`;
- timestamps were finite, non-negative and recorded with an explicit source;
- source-video SHA-256 values were unchanged after extraction;
- a repeat run without `--force` was blocked rather than overwriting outputs;
- every frame inherited label, identity, licence, consent and split grouping from its annotated source video.

No FaceForensics++ video was present, read or extracted during this verification.
