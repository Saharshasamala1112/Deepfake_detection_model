# Phase 3H.1 — Video Sampling Protocol

**Verification date:** 2026-12-01  
**Status:** IMPLEMENTED AND TESTED for deterministic sampling and clip planning; BLOCKED for real-data use.

This protocol defines how Phase 3H.1 turns a validated video into deterministic frame selections and temporal clips.

---

## 1. Strategies

| Strategy | Meaning | Configuration |
|---|---|---|
| `uniform` | Select up to `max_frames` frames uniformly across the available frame range. | `max_frames`, `start_frame`. |
| `every_n_frames` | Fixed-interval sampling: select frames at multiples of `step`. | `step`, `max_frames`, `start_frame`. |

Both strategies are deterministic and reuse `FrameSamplingConfig`, `plan_frame_indices` and `timestamp_seconds` from `core.temporal.sampling`.

## 2. Determinism

- Frame indices are returned as sorted tuples (unique; set-based uniform selection removes duplicates).
- Timestamps are `frame_index / fps`, rounded to 6 decimals; `None` when fps is unknown.
- Repeated identical inputs produce identical plans and identical frame selections.

## 3. Frame counts and short videos

- If the frame count is at or below `max_frames`, all available frames are selected.
- If fewer frames exist than requested, only available frames are selected; no synthetic frames are invented.

## 4. Pipeline sampling

`preprocess_video` computes `indices = plan_frame_indices(frame_count, config=sampling)`, derives timestamps, decodes selected frames, preprocesses them, and builds clips.

A configurable `max_frames_per_pass` resource limit truncates the selection before decoding.

## 5. Clip planning

`build_clips(frames, ...)` consumes ordered `(frame_index, timestamp_seconds)` pairs and emits clips of `clip_length` frames with `stride` between starts.

- Final windows shorter than `clip_length` are emitted with `complete=False`; they are never padded or duplicated unless a future explicit strategy is configured.

## 6. Status boundary

Sampling and clip planning: `IMPLEMENTED AND TESTED` on synthetic fixtures. Real-video sampling: `BLOCKED`.
