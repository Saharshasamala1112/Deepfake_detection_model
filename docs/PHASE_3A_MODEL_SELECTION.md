# IndicDeepGuard Phase 3A — Model Selection and Rationale

**Date:** 2026-11-29  
**Status:** `PARTIALLY IMPLEMENTED` — model catalog and safe factory are implemented and tested; no new trainable detector was added.

This document compares candidate architectures qualitatively. It does not report benchmark numbers, rank models by popularity or assert generalization. Every option is constrained by the Phase 2.5 finding that no authorised real dataset is available locally.

Only permitted implementation statuses are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Selection constraints

A candidate is useful only if it can be justified under these constraints:

- no dataset or weight download;
- no training in Phase 3A;
- no modification of `best_model.pth` or `training/model.pth`;
- no unverified licence or consent assumption;
- no silent replacement of identity/source-disjoint evaluation with random splits;
- no claim for a modality without a real model and labelled evaluation data.

The current checkout has one verified image checkpoint, one shared preprocessing path and synthetic software fixtures only.

---

## 2. Visual architecture comparison

| Approach | Advantages | Limitations | Compute / data dependency | Dataset dependency | Status here |
|---|---|---|---|---|---|
| EfficientNet-B0 baseline | Verified local checkpoint; strict loader; shared 128×128 preprocessing; low CPU cost; reproducible control | Single frame, no temporal context; ImageNet-normalized RGB may suppress subtle frequency cues; raw sigmoid is not calibrated | Low; existing CPU path | Authorised labelled real/test set needed for any research result | `IMPLEMENTED AND TESTED` as software |
| Xception-style detector | Deep residual separable convolutions are a common forensic backbone; strong spatial artifact induction; good ablation target | No local weights; larger than current baseline; must not be assumed better; still frame-level | Medium–high GPU recommended for training | Large annotated real/fake set with source and identity metadata | `NOT IMPLEMENTED` |
| Vision Transformer (ViT) | Global token interactions can capture dispersed manipulation context; patch tokens support attention inspection | Data-hungry; high compute; patch-localization is not causal explanation; overfits small or single-source datasets | High GPU; substantial training data | Diverse authorized datasets needed to justify global-context learning | `NOT IMPLEMENTED` |
| Frequency-domain forensic features | Can expose upsampling, compression and periodic artifacts missed in RGB; useful as an ablation branch | Transform parameters and normalization must be fixed; fragile to codec/resize changes; not a standalone authenticity proof | Low–medium for fixed transforms; branch training extra | Compression/resizing metadata and paired held-out transforms needed | `NOT IMPLEMENTED` |
| Spatial artifact / manipulation boundary | Directly targets blending seams, warping and inconsistent texture; aligns with forensic reports | Requires explicit boundary or region labels for supervised localization; Grad-CAM alone is not a validated boundary detector | Medium; annotation-heavy | Region-level or manipulation masks with provenance/consent | `NOT IMPLEMENTED` |

No row above is a performance claim. The comparison is based on model inductive bias, input requirements and local readiness.

---

## 3. Recommended first research implementation

**Recommendation:** keep EfficientNet-B0 as the frozen control model and make the first new research implementation an **ablatable two-stream visual model: RGB EfficientNet-B0 plus a lightweight frequency/artifact branch**, fused only by a simple learned head after governance approval.

Rationale:

1. **It preserves verified infrastructure.** The RGB stream can reuse the existing checkpoint, preprocessing and evaluator exactly.
2. **It creates a controlled ablation.** RGB-only, frequency-only and combined runs can be compared under identical identity/source splits.
3. **It targets a known forensic gap.** Frequency and artifact cues are a plausible complement to RGB texture without assuming a new architecture is better.
4. **It avoids premature large models.** ViT and Xception-style training are deferred until authorised data volume, compute and leakage-safe splits are known.
5. **It matches the claim boundary.** A branch that cannot be validated stays out of the reported result; no fabricated multimodal or localization score is needed.

This recommendation is a **plan**. The branch is `NOT IMPLEMENTED` and will not be built or trained in Phase 3A.

---

## 4. Video temporal analysis design

| Component | Design | Distinction | Status |
|---|---|---|---|
| Frame sampling | Deterministic `uniform` or `every_n_frames` plan with `max_frames`, `step` and `start_frame` | A plan, not detection | `IMPLEMENTED AND TESTED` |
| Frame-level feature extraction | Apply the verified image model to sampled frames through shared preprocessing | Frame-level only | Existing experimental path, `IMPLEMENTED AND TESTED` as software |
| Temporal feature aggregation | Future learned encoder over per-frame embeddings | No learned aggregator exists now | `NOT IMPLEMENTED` |
| Consecutive-frame inconsistency | Future sequential consistency model; current code only reports absolute score deltas above a caller threshold | Surface statistic, not a forensic conclusion | `PARTIALLY IMPLEMENTED` as score utility; model `NOT IMPLEMENTED` |
| Suspicious-frame localization | Future per-frame outputs with timestamps from real frame scores | Current suspicious indices come only from caller thresholds | `IMPLEMENTED AND TESTED` as aggregation utility |
| Video-level confidence aggregation | Mean of supplied frame scores and derived confidence, explicitly marked non-temporal | Not a video authenticity verdict | `IMPLEMENTED AND TESTED` as aggregation utility |

A real temporal model must be trained and evaluated on video-level labels with identity/source-disjoint splits. The existing frame-average path must never be renamed "temporal detection".

---

## 5. Audio spoof detection design

| Component | Candidate | Rationale / caution | Status |
|---|---|---|---|
| Log-Mel spectrogram | CNN over fixed-duration log-Mel patches | Familiar audio representation; duration truncation must be declared and must not itself be a classifier | Design only |
| LFCC | CNN or backend classifier over LFCC features | Common spoof-detection feature family; requires exact parameter documentation | Design only |
| CQCC | Complementary constant-Q feature | Useful for replay/synthesis comparisons; extractor version must be pinned | Design only |
| Learned waveform embedding | Fine-tuned audio encoder | Higher data need; licence/weight provenance must be verified | Design only |
| Attack categories | Replay, synthesis, voice conversion, `UNKNOWN` | Category labels must come from annotations, never filename guesses | Design only |

Explicitly rejected shortcuts:

- audio energy threshold;
- audio duration threshold;
- spectrogram image passed through the current image classifier.

`audio_detection_result` returns `NOT_SUPPORTED` and no prediction. Speaker-disjoint protocol preparation exists from Phase 2, but no audio model exists to evaluate.

---

## 6. Audio-video consistency design

A future consistency module must align three evidence sources:

1. acoustic events and speech timing from a real audio/ASR model;
2. lip motion and visual speech features from a real video model;
3. dataset-provided synchronization labels or provenance.

Required outputs would be:

- offset in milliseconds with uncertainty;
- frame timestamps and audio intervals for suspicious segments;
- per-modality reliability;
- explicit `MISSING`/`UNAVAILABLE` handling.

Phase 2's pair-integrity check only confirms that paired paths and metadata agree. It does not measure synchronization. Therefore `audio_video_consistency` remains `NOT IMPLEMENTED`, and the fusion interface refuses to combine audio/video scores as if consistency had been established.

---

## 7. Explainability and forensic evidence selection

- Image: preserve the real Grad-CAM artifact path; label it as a heatmap, not validated localization.
- Video: emit frame timestamps only from actual sampled frame scores or real annotations.
- Audio: emit intervals only from a real audio model or annotation.
- Modality confidence: copy from declared model results; never infer from missing output.
- Limitations: always included in serialized reports.

This design avoids the most common failure mode of multimodal demos: presenting unavailable or unsupported evidence as a confident result.

---

## 8. What would change the recommendation

The recommendation should be revisited if authorised data shows:

- very large, diverse, well-annotated real/fake corpora — a ViT or Xception-style backbone may then be justified;
- region-level manipulation masks — a supervised boundary branch becomes feasible;
- paired audio/video with sync labels — an AV consistency model can be scoped;
- speaker-disjoint audio with spoof labels — LFCC/CQCC or learned audio embeddings can be compared;
- Indic-language coverage with consent — language-specific evaluation can be designed.

Until then, the only defensible action is interface preparation and synthetic software verification.
