# Phase 3G — Controlled Visual Experiment Protocol

**Phase:** Phase 3G — authorized real-data integration and research validation.  
**Date:** 2026-11-29.  
**Protocol status:** `IMPLEMENTED AND TESTED` as existing gated infrastructure.  
**Experiment execution status:** `BLOCKED` — no eligible dataset, protected split or scoped training authorization exists.  

This document uses only the permitted engineering status labels: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`. It defines what must be true before an experiment may run. It does not approve or start an experiment.

---

## 1. Authoritative infrastructure reused

| Component | Contract |
|---|---|
| `core/model.py` | Canonical Phase 0 EfficientNet-B0; one logit where higher logit means `FAKE`; raw sigmoid is not calibrated |
| `core/preprocessing.py` | Authoritative RGB conversion, 128×128 resize and ImageNet normalization |
| `core/models/catalog.py` | Versioned `efficientnet_b0_v1` and `xception_v1` classifier specs |
| `core/training/gate.py` | `DatasetGateReport` and `TrainingAuthorization` gates |
| `core/experiments/config.py` | Versioned `VisualExperimentConfig`, schema `1.0` |
| `core/experiments/splits.py` | `ExperimentSplitSet` with group-disjoint validation |
| `core/experiments/gate.py` | Combined experiment eligibility gate |
| `core/experiments/runner.py` | Validation-only selection, one-time held-out access, isolated artifacts |
| `core/evaluation/` | Metrics, threshold analysis, calibration/ECE reporting and grouped breakdowns |
| `data_engineering/` | Manifest `1.0`, registry/governance `2.0`, group-aware splits and protocols |

No new training loop, evaluation metric, model loader or report schema was introduced.

---

## 2. Controlled benchmark declaration

Every future run must declare all of the following in a versioned `VisualExperimentConfig`. No value may be inferred from a directory name, filename, existing checkpoint or this protocol.

| Field | Required declaration |
|---|---|
| Dataset version | Explicit owner/release identity; must match the registry and manifest `dataset_source` |
| Manifest hash | SHA-256 of the exact validated JSONL manifest, recorded in `dataset_reference.json` |
| Split configuration | `split_id`, seed, group policy, ratios and opaque sample IDs; no hard overlap |
| Model architecture | `efficientnet_b0_v1` or `xception_v1`, catalog version `1.0.0` |
| Initialization strategy | From scratch or an explicitly authorized local checkpoint; no automatic pretrained downloads |
| Training configuration | Frozen `TrainingConfig` serialized into `training_config.json` |
| Random seed | Non-negative integer; identical for config, split reference and training seeding |
| Optimizer | One of `adam`, `adamw`, `sgd`; declared in config |
| Learning-rate schedule | One of `none`, `reduce_lr_on_plateau`, `cosine`, `step`; declared in config |
| Batch size | Positive integer declared in config |
| Epoch limit | Positive integer declared in config; early stopping uses validation only |
| Checkpoint-selection metric | One of `val_loss`, `val_accuracy`, `val_f1_score`, `val_roc_auc`, with `min`/`max` mode |
| Evaluation threshold policy | One frozen validation-derived threshold; held-out test used once after selection |
| Software/dependency versions | Python, PyTorch, torchvision, NumPy, OpenCV, OS and installed package versions captured with the run; no values invented here |

The existing `TrainingConfig` defaults are available (`optimizer=adam`, `scheduler=reduce_lr_on_plateau`, `batch_size=4`, `epochs=1`, `learning_rate=1e-4`, `validation_metric=val_loss`, `threshold=0.5`), but no default is an approval. The exact values must be chosen, documented and frozen before a run.

---

## 3. Model-specific conditions

### 3.1 EfficientNet-B0

- Model id: `efficientnet_b0_v1`, catalog version `1.0.0`.
- One-logit output; higher logit means `FAKE`.
- Phase 0 `core/model.py` remains canonical.
- The shipped `best_model.pth` is preserved and never overwritten.
- The shipped checkpoint has no documented dataset provenance and must not be described as trained on any candidate dataset.

### 3.2 Xception (`xception_v1`)

- Model id: `xception_v1`, catalog version `1.0.0`.
- One-logit output; higher logit means `FAKE`.
- Constructed through `build_visual_model`, not the legacy `build_image_model("xception_style")` path.
- Legacy `build_image_model("xception_style")` continues to raise `UnsupportedArchitectureError`; this behavior is preserved.
- `pretrained=True` requires an explicit verified local `pretrained_weights_path`; no pretrained-weight download is performed or allowed.
- No Xception checkpoint is authorized or present in this checkout.

### 3.3 Fair comparison

EfficientNet-B0 and Xception must use the same split IDs, seed, preprocessing profile, evaluation threshold policy and declared training budget. Different hyperparameters must be justified in the versioned config. No model may be called better without a legitimately executed, independently reviewed held-out comparison.

---

## 4. Training authorization gate

Training is prohibited until all 12 conditions are true and documented.

| # | Condition | Existing evidence object |
|---|---|---|
| 1 | Dataset is locally available | Registry `local_availability.status=PRESENT` and validated manifest paths |
| 2 | Dataset source and version identified | Manifest `dataset_source`, config `dataset_id`/`dataset_version` |
| 3 | Licence and permitted use documented | Registry `licence` and `research_use`; `licence.accepted=true` recorded by owner |
| 4 | Consent/provenance satisfied | Governance report and consent/provenance records |
| 5 | Labels and manipulation annotations explicit | Manifest validation and annotation provenance |
| 6 | File hashes valid | `validate --check-files` and governance hash checks |
| 7 | Group metadata adequate | `identity_id`, `speaker_id`, `source_video_id` or dataset-specific split group |
| 8 | Leakage checks pass | Split report and `detect_split_overlaps` with zero hard overlaps |
| 9 | Protected train/validation/test splits exist | `ExperimentSplitSet` and split manifests |
| 10 | Governance audit covers every sample | `research_eligible_ids` covers all split IDs; status `PENDING_HOLDOUT` or `COMPLETED` |
| 11 | Experiment config versioned | `VisualExperimentConfig` schema `1.0` |
| 12 | Scoped `TrainingAuthorization` exists | `approved=true`, `approval_id`, `approved_by`, ISO-8601 `timestamp_utc`, scope containing experiment/model id |

`TrainingConfig.explicit_training_approval` defaults to `False`. The authorization `approval_id` must match the config, and the scope must cover the experiment or model. Authorization is never generated by this code.

If any condition is missing, `VisualTrainer.fit()` and `VisualExperimentRunner.run()` return `BLOCKED` before an optimizer step, checkpoint write or held-out access.

---

## 5. Split and leakage protocol

1. Use one validated manifest with explicit `real`/`fake` labels and SHA-256 hashes.
2. Group by identity, speaker, source video or an explicit dataset-specific split group. Do not use `none` for research.
3. Keep originals and manipulated derivatives from the same source video in the same split.
4. Keep duplicate hashes in a single split.
5. Require non-overlapping opaque groups across train, validation and held-out test.
6. Record class distribution, dataset-source distribution and manipulation-category distribution for every split.
7. Verify zero overlap after assignment; do not weaken the check.
8. Use validation data for checkpoint selection and threshold freezing only.
9. Access the held-out test set exactly once, after checkpoint selection, and record `test_access_count=1`.
10. Never tune, restart or alter the config after seeing held-out results.

If identity or source-video metadata is unavailable, the exact blocker is reported and the experiment remains `BLOCKED`.

---

## 6. Evaluation metrics to report only with eligible held-out data

When an authorized held-out evaluation is legitimately performed, report:

- sample counts and class distribution;
- accuracy, precision, recall, F1-score;
- ROC-AUC and PR-AUC where both classes are present;
- confusion matrix;
- Brier score;
- expected calibration error where bin counts are statistically appropriate;
- threshold sensitivity as a descriptive validation analysis, never as held-out tuning;
- per-dataset and per-manipulation-category breakdowns;
- excluded/missing sample counts and reasons;
- evaluation limitations and claim boundary.

The existing framework can calculate these values. It does not make calibrated-uncertainty, generalization or superiority claims. ECE is a reported diagnostic, not proof that probabilities are calibrated.

---

## 7. Cross-dataset generalization protocol

A cross-dataset evaluation requires at least two distinct eligible dataset releases:

1. Train on one authorized dataset only.
2. Evaluate on a different authorized dataset release.
3. Verify label and manipulation-category compatibility from authoritative metadata.
4. Verify no identity, speaker, source-video, duplicate-hash or dataset-source overlap.
5. Preserve dataset provenance in the report.
6. Document compression, resolution, manipulation methods and collection differences.
7. Report domain-specific performance separately.

With only one eligible dataset, the protocol result is `BLOCKED`. An in-domain held-out split must never be described as cross-dataset generalization.

---

## 8. Robustness, localization and Indic-language protocols

### 8.1 Robustness

Future authorized robustness evaluation must use eligible labelled held-out data, a frozen checkpoint and a frozen threshold. Transform families to define and seed are JPEG compression, resizing, blur, noise, brightness/contrast and sharpening. The Phase 3E/3F in-memory previews are exploratory only and must not be converted into accuracy, degradation, calibration or robustness scores.

### 8.2 Localization

Localization research requires genuine manipulation-region annotations. Verify mask provenance, image-mask alignment, annotation semantics, manipulation coverage and identity/source grouping before evaluation. Grad-CAM and heuristic suspicious-region boxes are not ground-truth masks and must not be used as localization labels.

### 8.3 Telugu / Indic

Indic-language evaluation remains separate from the general visual benchmark. community-contributed or Swecha data requires explicit owner authorization, consent, language/dialect metadata, opaque speaker IDs and explicit manipulation labels. Do not voice-clone community members, infer labels or treat authentic speech as a deepfake corpus. Without a suitable labelled holdout, Telugu detection performance remains `BLOCKED`.

---

## 9. Artifact and reproducibility contract

A run creates a new `experiments/visual/<experiment_id>/` directory only after the gate passes. Existing directories and protected Phase 0 checkpoints are never overwritten. The documented artifacts are:

```text
config.json
gate_report.json
split_reference.json
dataset_reference.json
training_config.json
training_outcome.json
training_history.jsonl
training_summary.json
checkpoint_best.pth
checkpoint_metadata.json
evaluation_val.json
evaluation_test.json
error_analysis.json
result.json
```

Experiment results record the checkpoint SHA-256, manifest hash, seeds, gate report, one-time test access count and claim boundary. A completed software test is labelled `COMPLETED_SOFTWARE_TEST` and is never research evidence.

---

## 10. Current protocol status

| Stage | Status | Reason |
|---|---|---|
| Versioned config and gate infrastructure | IMPLEMENTED AND TESTED | Existing Phase 3B/3C code and synthetic tests |
| Real dataset selection | BLOCKED | No eligible local real dataset |
| Split reference creation | BLOCKED | No authoritative identity/source-video metadata for real data |
| Governance coverage | BLOCKED | Zero research-eligible samples |
| Scoped training authorization | BLOCKED | No explicit human authorization supplied |
| EfficientNet-B0 real run | BLOCKED | Gate conditions unmet |
| Xception real run | BLOCKED | Gate conditions unmet and no authorized checkpoint |
| Held-out evaluation | BLOCKED | No protected real holdout |
| Cross-dataset evaluation | BLOCKED | Fewer than two eligible datasets |
| Research conclusions | BLOCKED | No authorized experiment or independently reviewed result |

## 11. Exact next required action

Supply one authorized dataset with complete governance evidence, a protected group-disjoint split and a scoped written `TrainingAuthorization` matching a versioned `VisualExperimentConfig`. Only then may a controlled run be prepared; no research claim is permitted before an independently reviewed held-out result exists.
