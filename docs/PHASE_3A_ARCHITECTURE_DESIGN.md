# IndicDeepGuard Phase 3A — Architecture Design

**Date:** 2026-11-29  
**Branch:** `main...origin/main`  
**Overall status:** `PARTIALLY IMPLEMENTED` — software contracts, capability declarations, fusion interface, frame-planning utilities and forensic serialization are implemented and tested; trained temporal, audio and multimodal models remain `NOT IMPLEMENTED`.

This document describes a research-oriented modular architecture without claiming that unimplemented detection capabilities work. Phase 2.5 confirmed that no authorised real dataset is available locally, so no training, accuracy measurement, weight download or checkpoint change was performed.

Only the permitted implementation statuses are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Mandatory inspection result

Before changes, the working tree was inspected read-only:

- branch remained `main...origin/main`;
- all Phase 0–2 changes were uncommitted;
- baseline suite reported `77 passed, 2 warnings`;
- canonical image model was `core/model.py` with one EfficientNet-B0 logit;
- `core/preprocessing.py` was already the single source of visual preprocessing;
- `core/checkpoint.py` enforced `weights_only=True` and strict key/shape compatibility;
- `core/dataset.py` provided both folder and manifest image loaders;
- `train.py` and `evaluate.py` used the canonical model and blocked unsafe/missing data paths;
- backend exposed only `/health` and image `/analyze`;
- frontend rendered only real image-analysis results;
- audio, document and webcam pipelines already returned explicit `NOT_SUPPORTED`;
- video pipeline was explicitly experimental frame-based scoring with `temporal_analysis=False`;
- Phase 1/2 manifests, governance, splits, protocols and Swecha safeguards remained intact.

Nothing from that inspection was overwritten. The new Phase 3A packages sit alongside the existing modules rather than replacing them.

---

## 2. Design principles

1. **Preserve the baseline.** `core/model.py`, `best_model.pth`, `training/model.pth`, `train.py`, `evaluate.py`, backend and frontend behavior remain unchanged.
2. **Contracts before models.** Typed inputs/outputs make missing or unsupported evidence explicit.
3. **No invented scores.** A module may only emit a prediction when a real model produced a score.
4. **Centralized preprocessing.** The image adapter reuses `core/preprocessing.py` rather than introducing a second visual pipeline.
5. **Capability honesty.** Every declared capability states implementation status, runtime status, required artifacts and claim boundary.
6. **Leakage governance stays authoritative.** Phase 1/2 manifest, consent, provenance and identity/source split checks are unchanged.
7. **No dependency expansion.** All new modules use the already installed Python, NumPy, OpenCV and PyTorch stack.

---

## 3. Modular architecture

```mermaid
flowchart TD
    A[Input router] --> B[image]
    A --> C[video]
    A --> D[audio]
    A --> E[multimodal pair]

    B --> F[core/modalities/image.py]
    F --> G[core/preprocessing.py]
    G --> H[canonical EfficientNet-B0 core/model.py]
    H --> I[ModalityResult SUCCESS]

    C --> J[core/temporal/sampling.py]
    J --> K[caller-supplied frame scores]
    K --> L[core/temporal/aggregation.py]
    L --> M[FrameScoreSummary: no temporal model]
    C --> N[temporal_video_result: NOT_SUPPORTED]

    D --> O[core/modalities/audio.py]
    O --> P[feature plan only]
    O --> Q[audio_detection_result: NOT_SUPPORTED]

    E --> R[Phase 2 pair-integrity protocol]
    R --> S[AV consistency: NOT_SUPPORTED]

    I --> T[core/fusion/interface.py]
    M --> T
    Q --> T
    N --> T
    T --> U[FusionResult]
    U --> V[core/forensics/report.py]
    I --> W[core/explainability/evidence.py]
    W --> V
```

### Layer responsibilities

| Layer | Package | Responsibility | Status |
|---|---|---|---|
| Contracts | `core/interfaces/` | Typed `ModalityResult`, `EvidenceItem`, capability declarations | `IMPLEMENTED AND TESTED` |
| Model catalog | `core/models/` | Safe factory for the verified visual model; explicit stubs for others | `IMPLEMENTED AND TESTED` |
| Modality adapters | `core/modalities/` | Image inference wrapper; video/audio plans and unsupported results | `PARTIALLY IMPLEMENTED` |
| Temporal utilities | `core/temporal/` | Deterministic frame sampling and caller-score aggregation | `IMPLEMENTED AND TESTED` |
| Fusion | `core/fusion/` | Route declared results; refuse unvalidated score combination | `PARTIALLY IMPLEMENTED` |
| Explainability | `core/explainability/` | Pass through only supplied evidence; add declared confidence evidence | `IMPLEMENTED AND TESTED` |
| Forensics | `core/forensics/` | Deterministic JSON report with limitations and claim boundary | `IMPLEMENTED AND TESTED` |
| Trained temporal model | none | Sequential feature learning and inconsistency modeling | `NOT IMPLEMENTED` |
| Trained audio model | none | Spoof/synthesis/voice-conversion detection | `NOT IMPLEMENTED` |
| Validated fusion model | none | Reliability-weighted multimodal detection | `NOT IMPLEMENTED` |

---

## 4. Typed contracts

### `ModalityResult`

A result declares:

- `modality`: `image`, `video`, `audio` or `multimodal`;
- `status`: `SUCCESS`, `NOT_SUPPORTED`, `UNAVAILABLE`, `INVALID` or `MISSING`;
- prediction and probabilities only for `SUCCESS`;
- optional caller-supplied `reliability`;
- model name, supplied evidence, reasons and limitations.

Runtime status values are deliberately distinct from the five phase-level implementation statuses. A `NOT_SUPPORTED` runtime result is valid software behavior; it is not an implementation-status claim about the whole project.

### `EvidenceItem`

Supported evidence kinds:

- `prediction`;
- `suspicious_region`;
- `frame_timestamp`;
- `audio_interval`;
- `modality_confidence`;
- `limitation`.

The class validates normalized regions, non-negative timestamps, ordered intervals and unit-interval scores. It does **not** derive a region from a scalar prediction, a timestamp from a frame score, or an audio interval from a duration.

### Capability declarations

`core/interfaces/capabilities.py` publishes explicit declarations for image classification, Grad-CAM heatmaps, frame scoring, temporal modeling, audio spoof detection, audio-video consistency, fusion interface, validated fusion and forensic reporting. The report includes status counts and a project-wide claim boundary.

---

## 5. Visual path

The existing EfficientNet-B0 path is preserved:

```text
RGB uint8 image
  -> validate_rgb_image
  -> build_eval_transform
  -> image_to_batch
  -> DeepfakeModel(pretrained=False)
  -> one logit
  -> sigmoid => FAKE probability
  -> ModalityResult(SUCCESS)
```

`core/modalities/image.py` wraps this path for interface-level tests. It preserves the model's training/evaluation state, never downloads weights, and attaches no fabricated localization evidence.

The visual architecture catalog records EfficientNet-B0 as the only locally buildable model. Xception-style, Vision Transformer, frequency-domain and spatial-artifact approaches are documented as `NOT IMPLEMENTED`; the factory refuses to build them.

---

## 6. Video path

The video design separates three distinct things:

1. **Frame sampling** — deterministic index planning from known frame count/FPS.
2. **Frame-level scoring** — the existing image classifier applied to sampled frames.
3. **Temporal modeling** — sequential/learned inconsistency analysis, which does not exist.

`FrameSamplingConfig` supports `uniform` and `every_n_frames` strategies, bounded by `max_frames`, `step` and `start_frame`. `summarize_frame_scores` aggregates scores that a caller already obtained from a real frame-level model, records excluded low-reliability frames, reports suspicious frames against a caller threshold, and marks consecutive-score changes above a caller threshold. Its output explicitly sets `temporal_model_used=False` and `temporal_analysis=False`.

`temporal_video_result` always returns `NOT_SUPPORTED` until a real temporal model exists.

---

## 7. Audio path

The audio adapter is a design plan, not a classifier:

- feature candidates: `log_mel`, `lfcc`, `cqcc`, learned waveform embedding;
- attack categories: replay, synthesis, voice conversion, `UNKNOWN`;
- explicitly rejected classifiers: energy threshold, duration threshold, spectrogram-through-image-model;
- `audio_detection_result` returns `NOT_SUPPORTED` with no prediction or probability.

No audio file is decoded or scored in Phase 3A.

---

## 8. Audio-video consistency path

Phase 2 already validates explicit pair provenance through `validate_audio_video_pairs`. That check verifies paired paths and matching label/manipulation/identity/source fields; it is **not** synchronization or lip-motion analysis.

Phase 3A declares `audio_video_consistency` as `NOT IMPLEMENTED`. A future implementation must consume:

- aligned audio and video streams;
- explicit word/phoneme timing from a real speech model;
- explicit visual lip-motion features from a real video model;
- dataset-provided sync labels or annotation provenance;
- per-modality reliability.

Missing or unsupported modalities are excluded from fusion and never treated as genuine evidence.

---

## 9. Fusion interface

`fuse_modalities` implements deterministic routing:

| Situation | Behavior |
|---|---|
| One successful result | Pass through that result with `strategy=single_modality_passthrough`; explicitly state that no fusion occurred |
| Two or more successful results | Return `NOT_SUPPORTED`; never average, reweight or combine scores |
| Successful result below `min_reliability` | Exclude it with an explicit reason |
| Successful result without reliability when required | Exclude it for combination; allow single-modality passthrough with a limitation |
| `MISSING`, `UNAVAILABLE`, `INVALID`, `NOT_SUPPORTED` result | Exclude it; never use it as evidence |
| No successful result | Return `NO_EVIDENCE` or `NOT_SUPPORTED`, never a prediction |

This is a software-tested interface, not a scientifically validated fusion model. It prevents fabricated multimodal confidence scores.

---

## 10. Explainability and forensic evidence

`build_forensic_report` serializes:

- fusion result and included/excluded modalities;
- modality results with reasons and limitations;
- caller-supplied evidence only;
- a deterministic claim boundary;
- optional report limitations.

`write_forensic_report` writes sorted JSON and refuses to overwrite by default. Tests cover suspicious regions, frame timestamps, audio intervals and modality confidence supplied by fixtures. No test asks the system to infer any of those from a prediction.

---

## 11. API and frontend compatibility

No backend route, schema, service, pipeline, frontend source or configuration file was changed. Existing API tests are retained and extended only by schema/health compatibility assertions in `tests/test_phase3a.py`. The UI still displays only real image-pipeline results and real Grad-CAM artifact URLs.

---

## 12. Claim boundaries

This phase does **not** claim:

- research-grade accuracy or calibrated probabilities;
- cross-dataset or cross-manipulation generalization;
- Telugu or other Indic-language deepfake detection;
- audio spoof detection;
- video temporal detection;
- audio-video synchronization analysis;
- multimodal fusion detection;
- production readiness.

The only scientific outputs possible remain the existing image model's dataset-specific outputs, and no new performance number was computed in Phase 3A.

---

## 13. Unresolved research questions

1. Which visual backbone and artifact/frequency branch gives the best leakage-safe trade-off on authorised data?
2. What frame-sampling density preserves short manipulations without prohibitive compute?
3. Which acoustic features generalize across replay, synthesis and voice conversion for the target languages?
4. How should modality reliability be estimated without leaking dataset identity or recording conditions?
5. What synchronization annotations are available with explicit consent and provenance?
6. How should calibration be performed under group-disjoint and cross-dataset shifts?
7. Which compressions, resizing policies and noise conditions must be pre-registered for robustness evaluation?

Each question requires authorised data, governance clearance and a separately approved Phase 3B run.
