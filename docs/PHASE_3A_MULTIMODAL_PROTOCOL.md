# IndicDeepGuard Phase 3A — Multimodal Research Protocol

**Date:** 2026-11-29  
**Status:** `IMPLEMENTED AND TESTED` for protocol documentation and software gates; `BLOCKED` for actual research evaluation because no authorised real dataset exists.

This document defines how future evaluations must be prepared. It does not calculate or report any performance result. Phase 1/2 split and leakage tooling remains authoritative; this document adds Phase 3A metric applicability and modality gates.

Only permitted implementation statuses are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Claim gate

No result may be described as research-grade until all of the following are true:

1. Authorised local data is present with dataset identity, version and source recorded by the owner.
2. Dataset-specific licence/terms and consent documentation are verified.
3. Manifest records use explicit labels, manipulation types, source IDs and identity/speaker IDs.
4. Governance reports `research_eligible` for the evaluated subset.
5. A group-disjoint protocol reports `COMPLETED` with no hard leakage overlap.
6. The model and checkpoint used for the run are recorded with hashes.
7. Metrics are computed only on the actual held-out split.

Synthetic fixtures may verify loaders and contracts only. They must never be used for detection accuracy.

---

## 2. Evaluation scenarios

| Scenario | Question | Required metadata | Phase 1/2 builder | Current research status |
|---|---|---|---|---|
| In-domain identity-disjoint | Does the model work on unseen people from the same source? | `identity_id`, labels, source video | `in_domain` | `BLOCKED` without real data |
| Cross-dataset | Does it transfer to an unseen dataset/source? | At least two explicit `dataset_source` values | `cross_dataset` | `BLOCKED` without real data |
| Cross-manipulation | Does it detect unseen manipulation types? | Explicit fake `manipulation_type` | `cross_manipulation` | `BLOCKED` without real data |
| Speaker-disjoint audio | Does an audio model generalize to unseen speakers? | Explicit `speaker_id` for every audio record | `speaker_disjoint_audio` | `BLOCKED`; audio model `NOT IMPLEMENTED` |
| Telugu / Indic holdout | How does a model behave on a declared Indic-language subset? | `language`, dialect, consent, provenance | `telugu_holdout` | `BLOCKED`; no model evaluation |
| Audio-video paired | Are paired records provenance-consistent? | `av_pair_id` or explicit paths and matching metadata | `audio_video_pair_integrity` | Pair check implemented; real pairs `BLOCKED` |
| Robustness | How sensitive is a model to codec/resize/noise shifts? | Pre-registered transform grid and unchanged labels | Not automated in Phase 3A | `NOT IMPLEMENTED` |

Identity, speaker, source-video, split-group and SHA-256 overlaps remain hard errors. Random sample-level splitting is never a silent fallback.

---

## 3. Metric applicability

| Metric | Image | Video frame-level | Video temporal model | Audio spoof | AV consistency | Notes |
|---|---:|---:|---:|---:|---:|---|
| Accuracy | Yes | Only with video-level labels | Yes, after real implementation | Yes | Conditional | Must be reported with class distribution |
| Precision / recall / F1 | Yes | Only with video-level labels | Yes | Yes | Conditional | FAKE-positive convention must be stated |
| ROC-AUC | Yes, both classes present | Yes, both classes present | Yes | Yes | Conditional | `None` when a class is absent |
| Equal Error Rate (EER) | Not primary | Not primary | Not primary | Yes for spoof protocols | No | Requires score distribution and fixed threshold sweep |
| Calibration error (ECE/Brier) | Yes, after calibration study | Yes | Yes | Yes | Yes | Raw sigmoid is currently **not** calibrated |
| Per-dataset breakdown | Yes | Yes | Yes | Yes | Yes | Required for cross-dataset claims |
| Per-manipulation breakdown | Yes | Yes | Yes | Yes where categories exist | Yes | Requires explicit annotation labels |
| Leakage overlap count | Yes | Yes | Yes | Yes | Yes | Must be zero for hard fields |
| Sync offset error | No | No | No | No | Yes | Requires real sync labels; model `NOT IMPLEMENTED` |

No metric in this table has been computed for a research claim in Phase 3A.

---

## 4. Visual evaluation rules

1. Freeze preprocessing and checkpoint selection before reading test metrics.
2. Report image-level and video-level results separately.
3. For frame-level video scoring, name the output `experimental_frame_based_scoring`; do not call it temporal detection.
4. For a future temporal model, report the sampling plan, frames per video and aggregation rule.
5. For a future frequency/artifact branch, report RGB-only, branch-only and combined ablations under the same splits.
6. Report failure cases from invalid/unsupported files separately from scored samples.

---

## 5. Audio evaluation rules

1. Use speaker-disjoint splits only for cross-speaker claims.
2. Fix feature extraction parameters and extractor version before evaluation.
3. Report replay, synthesis and voice-conversion categories separately when annotations exist.
4. Report EER and operating-point precision/recall; do not treat energy or duration as a classifier.
5. If language/dialect is known, report it explicitly. If not, write `UNKNOWN`.

The audio model, feature extractor and EER computation are `NOT IMPLEMENTED` in this checkout. Protocol support is not audio detection.

---

## 6. Telugu and Indic-language rules

- Filter with `language="te"` for Telugu; never infer language from filename or speaker name.
- Swecha fake labels require `metadata.swecha_manipulation_label=ANNOTATED_FAKE`, explicit `manipulation_type` and `consent_status=CONSENTED`.
- Protocol builders return `metrics: null`; they prepare splits only.
- Do not aggregate Telugu results into non-Indic averages without an explicitly declared, authorised comparison plan.
- Do not claim Telugu deepfake detection without a valid Telugu evaluation.

---

## 7. Audio-video paired rules

A valid pair requires:

- explicit `av_pair_id`, or explicit audio/video paths in a `multimodal` record;
- matching label, manipulation type, identity, speaker and original source;
- existing files when paths are checked;
- duplicate pair IDs, unpaired records and mismatches treated as blockers.

Pair integrity is provenance validation only. A successful pair check does not establish synchronization, lip correspondence or multimodal authenticity.

---

## 8. Robustness protocol

Future robustness evaluation must pre-register:

- compression qualities/codecs;
- resize algorithms and target sizes;
- additive noise levels;
- brightness/contrast changes;
- frame sampling changes for video;
- sample-rate and codec changes for audio;
- whether transforms apply to train, validation, test or only test;
- the exact held-out group assignment under each transform.

Results must be reported per transform and per dataset. A single aggregate "robust accuracy" is not sufficient for a generalization claim.

---

## 9. Fusion evaluation rules

The current `core/fusion/interface.py` is a software-tested gate, not a fusion model. It:

- passes through exactly one successful modality result;
- refuses to combine multiple scores;
- excludes missing, unsupported, unavailable, invalid and low-reliability results;
- never assigns a fabricated multimodal score.

A future calibrated fusion study must report:

- unimodal baselines;
- each modality combination;
- missing-modality behavior;
- reliability estimation method;
- calibration before and after fusion;
- per-dataset and per-manipulation breakdowns.

No such study has been performed.

---

## 10. Reproducible command sequence for a future authorised dataset

```bash
python -m data_engineering.cli audit \
  --manifest /path/to/manifest.jsonl \
  --base-dir /path/to/dataset \
  --output /path/to/audit.json --force

python -m data_engineering.cli governance \
  --manifest /path/to/manifest.jsonl \
  --base-dir /path/to/dataset \
  --json-report /path/to/governance.json --force

python -m data_engineering.cli research-report \
  --manifest /path/to/manifest.jsonl \
  --base-dir /path/to/dataset \
  --seed 42 \
  --output /path/to/research_readiness.json --force
```

Only after these reports are unblocked may a separately approved evaluation write metrics to a new report path. `best_model.pth` and `training/model.pth` must remain untouched.
