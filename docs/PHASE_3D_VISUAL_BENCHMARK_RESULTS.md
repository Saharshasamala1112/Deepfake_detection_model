# IndicDeepGuard Phase 3D — Visual Benchmark Results

**Date:** 2026-11-29  
**Branch:** `main...origin/main`  
**Overall status:** `BLOCKED` — no authorised real-data experiment was executed.

This document intentionally contains **no benchmark result table and no performance numbers**. No accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score, calibration error, speed, superiority, robustness or generalization value exists for Phase 3D. Only the permitted status labels are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Benchmark decision

Real-data benchmarking is `BLOCKED` before training. The read-only audit found:

- no eligible local real dataset;
- no accepted dataset terms or permitted-use record;
- no consent/provenance package;
- no real explicit labels or manipulation categories;
- no verified real SHA-256 hashes;
- no opaque identity/source-video groups;
- no group-disjoint protected split or held-out test assignment;
- no governance report covering real split samples;
- no explicit scoped `TrainingAuthorization`.

A read-only gate probe returned `BLOCKED` with 21 distinct blockers and created no output directory. Training therefore did not start, model checkpoints were not produced, and the held-out set was never accessed.

## 2. Candidates in scope, not results

| Candidate | Catalog ID / version | Software status | Phase 3D benchmark status |
|---|---|---|---|
| EfficientNet-B0 control | `efficientnet_b0_v1` / `1.0.0` | `IMPLEMENTED AND TESTED` | `BLOCKED` |
| Xception-style detector | `xception_v1` / `1.0.0` | `IMPLEMENTED AND TESTED` | `BLOCKED` |
| Frequency/spatial descriptors | `frequency_features_v1`, `spatial_artifact_features_v1` | `IMPLEMENTED AND TESTED` | `BLOCKED` for real-data analysis |
| Descriptor-based classifier | none | `NOT IMPLEMENTED` | `NOT IMPLEMENTED` |

The Phase 0 canonical model remains EfficientNet-B0 with one logit where a higher logit means `FAKE`. The legacy `build_image_model("xception_style")` path still raises `UnsupportedArchitectureError`; Xception is available only through the Phase 3B catalog ID `xception_v1` / `build_visual_model`. Legacy `build_image_model("efficientnet_b0", pretrained=True)` still refuses weight downloads; new `pretrained=True` use requires an explicit local checkpoint path.

Both classifiers are software components only. No real trained checkpoint exists for either candidate.

## 3. Comparison protocol that was not executed

A valid future comparison must use, for both classifiers:

- the same authorised dataset identity/version and manifest;
- the same `split_id` with verified group-disjoint train/validation/test assignments;
- the same seed, preprocessing profile, batch size, optimizer, scheduler, learning rate, weight decay, epoch budget, imbalance policy and frozen threshold;
- validation-only checkpoint selection per model;
- a separate isolated `experiments/visual/<experiment_id>/` directory per model;
- a protected held-out test split evaluated exactly once after both checkpoints are frozen;
- matching dataset gate evidence and a scoped `TrainingAuthorization` whose `approval_id` and scope match the config.

These rules are implemented in the Phase 3C infrastructure and tested with in-memory/temporary software fixtures. They were not applied to real data in Phase 3D.

## 4. Metrics not produced

The following metrics are defined by `core.evaluation` but have no Phase 3D values:

- accuracy, precision, recall, F1-score;
- ROC-AUC and PR-AUC;
- confusion matrix;
- Brier score and expected calibration error;
- validation-only threshold analysis;
- per-manipulation and per-dataset breakdowns;
- opaque-ID false-positive and false-negative listings;
- parameter count, training duration, device and checkpoint hash comparisons.

No value was imputed from a synthetic fixture, historical document, training loss, model architecture or software test. AUC values would be reported as `None` for an absent class, never fabricated.

## 5. Held-out evaluation status

**Status: `NOT IMPLEMENTED` for a real held-out evaluation; prerequisites `BLOCKED`.**

No real held-out split exists locally. No held-out labels or scores were supplied. No `evaluation_test.json` was produced in `experiments/visual/`. The runner's one-time test-access behavior is `IMPLEMENTED AND TESTED` only with software tests in pytest temporary directories; those artifacts are not research evidence.

No tuning, checkpoint selection, threshold choice or error analysis used a held-out set.

## 6. Artifact and checkpoint evidence

`experiments/visual/` remains an empty experiment root apart from its `README.md`; no Phase 3D run directory was created.

Protected checkpoints remain unchanged:

```text
best_model.pth        acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb
training/model.pth    17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008
```

No new model checkpoint, evaluation report or result JSON was written.

## 7. Verification performed

```text
python3 -m compileall -q core data_engineering backend tests
  -> no output, exit 0

python3 -m pytest -q
  -> 180 passed, 2 warnings

python3 -m pytest -q tests/test_phase3c.py tests/test_phase3b.py tests/test_phase3a.py
  -> 103 passed, 2 warnings

python3 -m data_engineering.cli validate --manifest examples/synthetic_manifest.jsonl --check-files
  -> status valid, 12 software-fixture records

python3 -m data_engineering.cli governance --manifest examples/synthetic_manifest.jsonl
  -> research_readiness_status BLOCKED, research_eligible 0

read-only Phase 3D gate probe
  -> BLOCKED, 21 blockers, no output directory created

sha256sum best_model.pth training/model.pth
  -> unchanged hashes shown in section 6

git diff --check
  -> no output, exit 0
```

The two pytest warnings are pre-existing Starlette/`python-multipart` and anyio deprecations. All tests are software tests; none supplies benchmark evidence.

## 8. Limitations

- No EfficientNet-B0 versus Xception comparison was executed.
- No model is described as better, more robust, calibrated or production-ready.
- No Indic-language, Telugu, cross-dataset or cross-manipulation claim is supported.
- Frequency/spatial outputs remain descriptors, not trained detectors, localization or proof of manipulation.
- Historical performance documents are not authoritative for Phase 3D.
- Absence of a result table here is deliberate: no authorised real-data run exists.

## 9. Exact next action

Supply an eligible local dataset, complete the registry/governance/split evidence package and issue a scoped signed `TrainingAuthorization` matching a versioned `VisualExperimentConfig`. Only then execute two isolated Phase 3C runs under identical conditions, select checkpoints on validation only, evaluate the protected held-out split once per frozen model, and independently review the resulting reports before publishing any comparison.

See `docs/PHASE_3D_DATASET_INTEGRATION.md`, `docs/PHASE_3C_EXPERIMENT_PROTOCOL.md` and `docs/PHASE_3D_IMPLEMENTATION_REPORT.md`.
