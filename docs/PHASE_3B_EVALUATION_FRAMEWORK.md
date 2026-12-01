# IndicDeepGuard Phase 3B — Evaluation Framework

**Status:** `IMPLEMENTED AND TESTED` for metric software; research evaluation `BLOCKED`.

This document describes the evaluation utilities added in Phase 3B. They compute metrics only from caller-supplied labels and scores. No result is produced from synthetic fixtures, and no benchmark number is claimed. Only the permitted implementation statuses are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Input contract

`core/evaluation/metrics.py` defines `EvaluationSample` with:

- `sample_id`: non-empty opaque identifier (no raw personal data);
- `label`: `0` for real, `1` for fake;
- `fake_probability`: finite value in `[0, 1]`;
- `manipulation_type` and `dataset_source`: non-empty declared strings, default `UNKNOWN`.

Invalid values are rejected at construction. This keeps grouping metadata explicit rather than inferred from files or filenames.

`collect_dataset_scores(model, dataset, ...)` runs one-logit inference over a dataset, checks that the model emits exactly `(B, 1)`, and wraps declared dataset metadata (`sample_id`, `manipulation_type`, `dataset_source`) without inventing values. Missing metadata becomes `UNKNOWN` / an index-derived opaque ID.

---

## 2. Metrics implemented

**Status: `IMPLEMENTED AND TESTED`**

| Metric | Implementation | Notes |
|---|---|---|
| Accuracy, precision, recall/sensitivity, specificity, F1 | `core.metrics.binary_metrics` reused with a caller threshold | Confusion matrix includes TN/FP/FN/TP |
| ROC-AUC | `core.metrics.roc_auc_score` with average ranks for ties | Returns `None` if a class is absent |
| PR-AUC | `pr_auc_score` | Threshold sweep with a non-increasing precision envelope; `None` if positives are absent |
| Brier score and expected calibration error | `calibration_analysis` | Equal-width bins, deterministic; ECE uses bin-count weighting |
| Threshold sweep | `threshold_analysis` | Accuracy/precision/recall/F1 and FP/FN at each candidate threshold |
| Per-manipulation and per-dataset breakdowns | `_group_metrics` inside reports | Counts, distribution and the metric set per declared group |
| Error analysis | `error_analysis` | Counts and capped opaque sample IDs for FP/FN by manipulation type |

`compute_visual_metrics(samples, threshold=0.5)` returns a complete JSON-safe metric dictionary. Empty input is rejected rather than silently producing zero.

Calibration is reported, not claimed: raw sigmoid outputs are not calibrated probabilities. The report explicitly states this.

---

## 3. Threshold discipline

**Status: `IMPLEMENTED AND TESTED`**

`threshold_analysis` is descriptive only. It records operating points and the highest descriptive F1, but its claim boundary explicitly warns that selecting a threshold on the held-out test set would leak test information. Thresholds must be frozen on validation data before test evaluation. No test-set threshold tuning is performed or recommended.

---

## 4. Reports and claim boundaries

`build_evaluation_report(samples, *, experiment_id, model_id, checkpoint_path, split_name, threshold, software_test)` assembles:

- `status`, `schema` (`indicdeepguard_visual_evaluation_v1`), identity and split fields;
- `software_test` flag and sample count;
- `metrics`, `threshold_analysis`, `per_manipulation`, `per_dataset`, `error_analysis`;
- an explicit claim boundary stating that the report describes only supplied labels and scores and that software tests never constitute research evidence, accuracy, calibration, cross-dataset generalization or Indic-language detection.

Empty input returns `status="BLOCKED"` with no metrics. `write_evaluation_report` writes deterministic JSON and refuses to overwrite an existing file.

---

## 5. Supported and unsupported claims

| Item | Status |
|---|---|
| Binary metric calculations | `IMPLEMENTED AND TESTED` |
| ROC-AUC / PR-AUC | `IMPLEMENTED AND TESTED` |
| Confusion matrix and class distribution | `IMPLEMENTED AND TESTED` |
| Threshold and calibration analysis | `IMPLEMENTED AND TESTED` |
| Per-manipulation and per-dataset breakdowns | `IMPLEMENTED AND TESTED` |
| Error analysis with opaque IDs | `IMPLEMENTED AND TESTED` |
| Report writing without overwrite | `IMPLEMENTED AND TESTED` |
| Research benchmark result | `BLOCKED` — no authorised labelled held-out data |
| Cross-dataset / Telugu / calibration claims | `NOT IMPLEMENTED` |

---

## 6. Verification and boundaries

Metric software was verified with deterministic hand-checked label/score arrays and in-memory synthetic tensors. No accuracy, precision, recall, F1, ROC-AUC, PR-AUC, ECE or other number in this repository is presented as a measured model result. See `docs/PHASE_3B_IMPLEMENTATION_REPORT.md` for exact commands and results.
