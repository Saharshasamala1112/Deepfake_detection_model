# Phase 3H.3 — Segment Decoding Protocol

**Status:** IMPLEMENTED AND TESTED (software protocol only)  
**Date:** 2026-12-09

## 1. Purpose

Define the deterministic protocol that converts per-frame temporal localization logits into suspicious temporal segments. The decoder never runs a model and never invents scores, frame indices or timestamps.

Module: `core/temporal/segments.py`  
Entry point: `decode_suspicious_segments(frame_logits, *, frame_indices, timestamps_seconds=None, mask=None, config=None)`

## 2. Inputs

- `frame_logits`: 1-D sequence or tensor `(T,)`, or a tensor `(T, 1)`. Raw logits, finite real numbers. NaN and infinity are rejected.
- `frame_indices`: length `T`, non-negative integers, strictly increasing among valid positions. These are original video frame indices, not sampled-position ordinals.
- `timestamps_seconds` (optional): length `T`, each entry a finite non-negative number or `None`. Must be non-decreasing among valid positions with known timestamps.
- `mask` (optional): boolean sequence or tensor `(T,)`. `True` = valid frame. Default: all valid.
- `config`: `SegmentDecoderConfig`.

Padded positions are ignored entirely: they neither form nor break segments and never contribute to aggregation.

## 3. Configuration

| Field | Default | Meaning |
|---|---|---|
| `score_threshold` | `0.5` | Candidate if uncalibrated score `>=` threshold (inclusive) |
| `min_frames` | `1` | Minimum included frames per segment |
| `min_duration_seconds` | `None` | Minimum timestamp span; requires timestamps for every included frame |
| `max_gap_positions` | `0` | Maximum valid non-candidate positions bridged between candidates |

These are configuration values only. None is an experimentally validated default, and the threshold applies in uncalibrated sigmoid-score space, not raw-logit space.

## 4. Algorithm

1. Validate all input lengths, dtypes, finiteness, index monotonicity and timestamp ordering.
2. Compute the uncalibrated score of each position as a numerically stable sigmoid of the raw logit.
3. Walk valid positions in order. A position is a candidate when `score >= score_threshold`.
4. Consecutive candidates join the current run. After a gap of `g` valid non-candidates, the next candidate joins only if `g <= max_gap_positions`; otherwise a new run starts. The gap counter is measured in sampled valid positions, not seconds.
5. Drop runs shorter than `min_frames`.
6. Compute each run's timestamp span. Drop runs shorter than `min_duration_seconds`. If a timestamp is missing, raise rather than guess.
7. Assign `SEG_0000`, `SEG_0001`, ... in chronological order and return an immutable tuple.

Included frame indices are exactly the threshold-exceeding frames of the run; frames bridged by gap merging are not included in the segment's frame list or aggregates.

## 5. Interval Convention

- `start_frame_index` / `end_frame_index` are **inclusive** original frame indices.
- `start_timestamp_seconds` / `end_timestamp_seconds` are the timestamps of the first and last included frames.
- `duration_seconds` is `end - start`: a span, not a count. A one-frame segment has duration `0.0`.
- No half-frame extension is applied. The end timestamp is **not** an exclusive interval boundary; it is the last included frame's timestamp.

## 6. Segment Fields

| Field | Description |
|---|---|
| `segment_id` | Deterministic chronological identifier |
| `start_frame_index`, `end_frame_index` | Inclusive original frame bounds |
| `frame_indices` | Included original frame indices (strictly increasing) |
| `timestamps_seconds` | Timestamp per included frame (`None` when unknown) |
| `start_timestamp_seconds`, `end_timestamp_seconds` | First/last included timestamps |
| `valid_frame_count` | Number of included frames |
| `mean_raw_logit`, `max_raw_logit` | Aggregates over included raw logits |
| `mean_uncalibrated_score`, `max_uncalibrated_score` | Aggregates over sigmoid scores, not probabilities |
| `score_threshold` | Threshold used |
| `decoder_config` | Full decoder configuration (serialized) |
| `status` | `COMPLETE` when all included timestamps are known, else `PARTIAL_TIMESTAMPS` |
| `claim_boundary` | Explicit non-calibration, non-validation statement |

## 7. Worked Examples

### 7.1 Gap merging

Input logits `[5.0, -5.0, 5.0]`, frame indices `[0, 4, 8]`, timestamps `[0.0, 0.4, 0.8]`, threshold `0.5`.

| Position | Frame | Timestamp | Score | Candidate |
|---|---|---|---|---|
| 0 | 0 | 0.0 | 0.993307 | yes |
| 1 | 4 | 0.4 | 0.006693 | no |
| 2 | 8 | 0.8 | 0.993307 | yes |

- `max_gap_positions=0`: two segments, `(0,)` and `(8,)`.
- `max_gap_positions=1`: one segment, frames `(0, 8)`, timestamps `(0.0, 0.8)`, duration `0.8`.

### 7.2 Minimum duration with irregular sampling

Frame indices `[0, 1, 2, 3, 10]`, timestamps `[0.0, 0.1, 0.2, 1.0, 2.0]`, logits `[5.0, 5.0, -5.0, 5.0, 5.0]`.

| Run | Frames | Duration | Kept with `min_duration_seconds=0.5` |
|---|---|---|---|
| 1 | (0, 1) | 0.1 | no |
| 2 | (3, 10) | 1.0 | yes |

Equal frame counts would be misleading here; duration is derived from the supplied timestamps.

### 7.3 Padded positions are ignored

Logits `[5.0, 5.0, 100.0, 5.0]`, mask `[True, True, False, True]`, frame indices `[0, 4, 8, 12]`.

The padded frame 8 is not a candidate and does not break the run: the result is one segment with frames `(0, 4, 12)`. A padded position with a large logit never creates a segment on its own.

### 7.4 Threshold boundary

A raw logit of `0.0` gives a score of exactly `0.5`. With `score_threshold=0.5` it is included; with `0.5 + 1e-9` it is excluded.

## 8. Determinism

For identical inputs the decoder returns identical immutable segments (dataclass equality), including the serialized decoder configuration. There is no randomness, no time dependence and no hidden state.

## 9. Error Handling

`SegmentDecodingError` (a `ValueError`) is raised for:
- length mismatches between logits, indices, timestamps or mask;
- non-numeric, NaN or infinite logits;
- non-boolean mask entries;
- negative or non-integer frame indices;
- frame indices not strictly increasing among valid positions;
- timestamps decreasing among valid positions;
- `min_duration_seconds` set while an included frame has no timestamp;
- invalid configuration values.

Empty logits or an all-padding mask return an empty tuple, because there is nothing to decode.

## 10. Evidence Mapping

`temporal_localization_evidence(result)` converts segments into existing `EvidenceItem` objects:
- one `frame_timestamp` item per segment (start frame index and start timestamp; the existing `interval` field only when `start < end`);
- one `limitation` item when any segment exists.

No `score` is emitted, because the existing field is unit-bounded and would be read as calibrated confidence. The canonical `indicdeepguard_forensic_evidence_v1` schema is unchanged.

## 11. Limitations

- Thresholds and filters are not empirically validated.
- Scores are uncalibrated; segments are not forensic conclusions.
- No ground-truth annotation comparison or localization metric exists in this phase.
- Gap merging is in sampled-position space, not seconds; irregular timestamp handling applies to duration and reported timestamps.
