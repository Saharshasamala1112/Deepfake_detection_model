# Phase 3G — Benchmark Results Record

**Phase:** Phase 3G — authorized real-data integration and research validation.  
**Date:** 2026-11-29.  
**Overall benchmark status:** `BLOCKED`.  
**Research-validated result status:** `NOT IMPLEMENTED`.  

This document uses only the permitted engineering status labels: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

**This is intentionally not a performance result table.** No accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, ECE, confidence interval, degradation percentage, speedup, comparison claim or generalization claim is reported. No value was imputed from synthetic fixtures, historical documents, model architecture, software tests or an existing checkpoint.

---

## 1. Why no benchmark result exists

A real-data visual benchmark requires all of the following before execution:

1. an authorized local dataset with a documented identity and version;
2. accepted licence/terms and explicit permitted research use;
3. consent, provenance and annotation provenance records;
4. explicit real/fake labels and manipulation categories;
5. valid SHA-256 hashes for every sample;
6. opaque identity and source-video grouping metadata;
7. a group-disjoint train/validation/test split with zero hard overlaps;
8. a governance report classifying every split sample as `research_eligible`;
9. a versioned `VisualExperimentConfig`;
10. a scoped, human-supplied `TrainingAuthorization` matching that config.

None of these conditions is satisfied for a real dataset in this checkout. Training and held-out evaluation were therefore not started.

---

## 2. Gate probe performed

A non-writing probe constructed a real-data `VisualExperimentConfig` with experiment id `phase3g_readiness_probe`, model `efficientnet_b0_v1`, dataset id `authorized_real_dataset`, seed `20261129`, and nonexistent manifest/split paths. It supplied no split set, governance report, dataset gate evidence or authorization.

`check_experiment_gate()` returned `status=BLOCKED` with these exact blockers:

1. `authorized_local_dataset must be True before real-data training`
2. `consent_documented must be True before real-data training`
3. `dataset_identity must be documented as a non-empty string`
4. `dataset_version must be documented as a non-empty string`
5. `duplicate_leakage_checks_pass must be True before real-data training`
6. `explicit_labels must be True before real-data training`
7. `explicit_training_approval is False in the experiment config`
8. `governance eligibility cannot be checked without a split reference`
9. `held_out_test_protected must be True before real-data training`
10. `identity_source_disjoint_splits must be True before real-data training`
11. `licence_verified must be True before real-data training`
12. `manifest file not found: examples/phase3g_manifest.jsonl`
13. `manipulation_labels_traceable must be True before real-data training`
14. `no governance report was supplied`
15. `no registry entry matches the declared dataset_id`
16. `no scoped TrainingAuthorization was supplied`
17. `no verified ExperimentSplitSet was supplied`
18. `permitted_use must be True before real-data training`
19. `provenance_documented must be True before real-data training`
20. `split reference file not found: examples/phase3g_split_reference.json`

The probe created no manifest, split, experiment directory, checkpoint or evaluation report. It is evidence for stopping, not a partially passed gate.

---

## 3. Experiment status table (not performance results)

| Experiment | Status | Metrics | Reason |
|---|---|---|---|
| EfficientNet-B0 real-data training | `BLOCKED` | None | No eligible dataset, protected split or scoped authorization |
| EfficientNet-B0 validation selection | `BLOCKED` | None | Training never started |
| EfficientNet-B0 held-out evaluation | `BLOCKED` | None | No protected held-out test set |
| Xception (`xception_v1`) real-data training | `BLOCKED` | None | Same gate blockers; no authorized checkpoint exists |
| Xception validation selection | `BLOCKED` | None | Training never started |
| Xception held-out evaluation | `BLOCKED` | None | No protected held-out test set |
| EfficientNet-B0 vs Xception comparison | `BLOCKED` | None | No legitimate run to compare |
| Cross-dataset generalization | `BLOCKED` | None | Fewer than two eligible datasets |
| Authorized robustness benchmark | `BLOCKED` | None | No labelled held-out data or approved procedure |
| Ground-truth localization benchmark | `BLOCKED` | None | No annotated masks or localization model |
| Telugu/Indic detection evaluation | `BLOCKED` | None | No eligible labelled language-specific holdout |

---

## 4. Requested metrics intentionally absent

| Metric | Status | Reason |
|---|---|---|
| Accuracy / precision / recall / F1 | `NOT IMPLEMENTED` for this phase | No authorized held-out predictions |
| ROC-AUC / PR-AUC | `NOT IMPLEMENTED` for this phase | No authorized held-out scores with both classes |
| Confusion matrix | `NOT IMPLEMENTED` for this phase | No authorized labels and predictions |
| Brier score | `NOT IMPLEMENTED` for this phase | No authorized probability predictions |
| Expected calibration error | `NOT IMPLEMENTED` for this phase | No authorized evaluation; raw sigmoid is not calibrated |
| Threshold sensitivity | `NOT IMPLEMENTED` for this phase as a research result | Threshold analysis requires frozen validation data and approved evaluation |
| Per-dataset / per-manipulation breakdown | `NOT IMPLEMENTED` for this phase | No eligible dataset or manipulation annotations |
| Confidence intervals | `NOT IMPLEMENTED` for this phase | No legitimate sample results |
| Cross-dataset performance | `NOT IMPLEMENTED` for this phase | No second eligible dataset |

The existence of metric code is not a result. No metric was computed on synthetic fixtures and presented as research evidence.

---

## 5. Artifact and checkpoint record

| Artifact | Status |
|---|---|
| `experiments/visual/<experiment_id>/` run directory | `NOT IMPLEMENTED`; none created by Phase 3G |
| `evaluation_test.json` | `NOT IMPLEMENTED`; none created |
| New experiment checkpoint | `NOT IMPLEMENTED`; none created |
| Protected `best_model.pth` | Preserved; not overwritten |
| Protected `training/model.pth` | Preserved; not overwritten |
| Model provenance for shipped checkpoints | `BLOCKED`; no dataset provenance was found or fabricated |

---

## 6. Claim boundary

Phase 3G establishes that the research benchmark is `BLOCKED`, not that any model performs well or poorly. No model is described as superior, calibrated, robust, localized, generalized or production-ready. Grad-CAM, heuristic suspicious-region boxes and exploratory robustness previews remain review aids only.

## 7. Exact next required action

Provide one authorized dataset with complete governance evidence, a protected group-disjoint split and a scoped written `TrainingAuthorization` matching a versioned `VisualExperimentConfig`. Only after those prerequisites are independently verified may a controlled run and one-time held-out evaluation be scheduled.
