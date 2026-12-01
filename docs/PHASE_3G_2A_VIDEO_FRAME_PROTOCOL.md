# Phase 3G.2A — DFDC Preview Video Frame Protocol

**Status:** frame preparation tooling implemented and tested with synthetic videos only.  
**Rule:** frames are derived artifacts. They inherit source-video governance and are never treated as independent sources, independent labels or independent identities.

Phase 3G.2A reuses the existing `data_engineering/video_frames.py` implementation unchanged. No second frame extractor, sampling policy or frame schema was introduced.

---

## 1. Configuration

`FrameExtractionConfig` is frozen and hashable. DFDC Preview commands normally use:

```python
FrameExtractionConfig(
    version="dfdc_preview_frame_v1",
    sampling="uniform",
    max_frames_per_video=8,
    start_fraction=0.0,
    end_fraction=1.0,
    image_format="png",
    min_width=64,
    min_height=64,
)
```

The shared module's default `version` remains `faceforensics_frame_v1`; callers must pass a DFDC-specific version explicitly. All other defaults are unchanged. Output directories are named `<version>_<config_hash[:12]>`, so a changed configuration cannot silently overwrite an older frame set.

---

## 2. Deterministic bounded sampling

- Frames are selected from a deterministic uniform index schedule over the video's reported frame count.
- `max_frames_per_video` bounds work; the whole video is not exported.
- `start_fraction` and `end_fraction` are validated numeric values in `[0, 1]` with `start < end`.
- Each frame index is seeked explicitly, decoded as a 3-channel image, written, and read back for validation.
- The same manifest, config and source videos reproduce the same frame hashes and metadata.

---

## 3. Source-video provenance

Every frame record inherits from its source video:

- label and manipulation type;
- `dataset_source`, identity, licence, consent, collection source and split group;
- original source-video ID and original file hash;
- explicit `label_source: inherited_from_annotated_source_video`.

Additional explicit frame metadata includes:

| Field | Meaning |
|---|---|
| `source_sample_id` | Source video manifest ID. |
| `source_file_path`, `source_file_hash` | Exact source reference and SHA-256. |
| `source_video_id` | Explicit target/source-video relationship token. |
| `frame_index`, `requested_frame_index` | Decoded index and requested index. |
| `timestamp_seconds`, `timestamp_source` | Captured milliseconds when available, otherwise frame index divided by FPS. |
| `source_video_fps`, `source_frame_count`, `source_duration_seconds` | Explicit video metadata used for sampling. |
| `frame_dimensions` | Decoded width and height. |
| `frame_config_hash`, `frame_version`, `frame_sampling` | Reproducibility record. |
| `seek_position_delta` | Difference between reported seek position and requested index. |

Frame sample IDs use the shared module's `FF_FRAME_` prefix; provenance fields identify the actual DFDC Preview source video. The prefix is a stable implementation artifact, not a FaceForensics++ data claim.

---

## 4. Immutability and failure behavior

The extractor refuses an output directory that would contain original media. Existing frame files are refused unless `--force` is supplied. Source videos are opened read-only and their SHA-256 hashes are checked before and after extraction in tests.

Failures are recorded per sample and include:

- non-video modality;
- missing source file or source SHA-256 mismatch;
- undecodable video or invalid FPS/frame count;
- undecodable frame or wrong channel count;
- dimensions below configured minimums;
- existing output without `--force`;
- failed write, readback or manifest validation.

A partial run is reported as `COMPLETED_WITH_FAILURES`; no failure is converted into a label or a pass.

---

## 5. Leakage boundary

Frames remain derivatives of one source video. Splitting or evaluating frames as independent samples would create leakage; the workflow therefore:

- keeps all frames grouped under `source_sample_id` and `source_video_id`;
- inherits `split_group` from the annotated source video;
- uses `dfdc-split` on source-video records, not extracted frames, for protected assignment;
- reports identity/source overlap from the existing leakage checks.

No frame-level benchmark, video-level score aggregation or held-out evaluation is implemented in this phase.

---

## 6. Command and outputs

```bash
python -m data_engineering.cli dfdc-frames \
  --manifest /path/to/dfdc_preview_manifest.jsonl \
  --base-dir /path/to/authorized/DFDC Preview \
  --output-dir /path/to/output/frames \
  --max-frames 8 \
  --version dfdc_preview_frame_v1 \
  --force
```

Outputs: `frames_config.json`, `frame_report.json`, `frame_manifest.jsonl` and versioned image directories. Exit `0` means extraction completed; exit `2` means no complete frame set was produced.

All Phase 3G.2A frame tests use tiny locally generated videos. They verify determinism, timestamps, source-video IDs, SHA-256 integrity, versioned output, non-destructive behavior and refusal to overwrite without `--force`. They are not DFDC Preview samples and cannot support research claims.

See [`docs/PHASE_3G_2A_METADATA_PROTOCOL.md`](PHASE_3G_2A_METADATA_PROTOCOL.md) for source-video relationship rules.
