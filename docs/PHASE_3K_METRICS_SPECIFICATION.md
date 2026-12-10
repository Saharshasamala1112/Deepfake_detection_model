# Phase 3K — Metrics Specification

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/evaluation/research_metrics.py`

## 1. Purpose

Define the binary classification metrics used for research evaluation, their exact semantics, and how undefined metrics are represented. This extends the legacy `core.metrics` and `core.evaluation.metrics` helpers without changing them.

## 2. Conventions

- **Positive class:** FAKE = label `1`; REAL = label `0`. Higher score means stronger FAKE evidence.
- **Inputs:** labels are binary `0/1`; scores are probabilities in `[0, 1]`. Raw logits must be converted explicitly with `logits_to_probabilities` (numerically stable sigmoid).
- **Threshold:** caller-supplied, inclusive (`score >= threshold`). No threshold is optimized inside the metric function.
- **Undefined metrics:** returned as `None` with `metric_status[name] == "UNDEFINED"` and a reason. They are never replaced by `0.0` or `NaN`.

## 3. Metric Definitions

Version: `indicdeepguard_metrics_v1`.

### Threshold-dependent (at the declared threshold)

| Metric | Definition |
|---|---|
| Accuracy | `(TP + TN) / N` |
| Balanced accuracy | `(sensitivity + specificity) / 2` |
| Precision (PPV) | `TP / (TP + FP)` |
| Recall (sensitivity) | `TP / (TP + FN)` |
| Specificity | `TN / (TN + FP)` |
| Negative predictive value | `TN / (TN + FN)` |
| F1 | `2PR / (P + R)` |
| False-positive rate | `FP / (FP + TN)` |
| False-negative rate | `FN / (FN + TP)` |
| Matthews correlation coefficient | `(TP·TN − FP·FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))` |
| Cohen's kappa | `(p_o − p_e) / (1 − p_e)` |

### Ranking (threshold-free)

| Metric | Definition |
|---|---|
| ROC-AUC | Mann-Whitney rank statistic with average ranks for ties; undefined when one class is absent |
| PR-AUC | Precision-recall envelope integral; undefined when no positive class exists |

## 4. Undefined Conditions

- A denominator of zero: e.g. precision with no predicted positives, specificity with no negatives, MCC with a constant class or prediction, kappa when expected agreement is 1.
- Ranking metrics when only one class is present.
- The report lists `undefined_metrics` and `undefined_reasons` explicitly.

This differs deliberately from the legacy `binary_metrics`, which returns `0.0` for some undefined ratios. The legacy behavior is preserved unchanged for backward compatibility; new research code must use the explicit report.

## 5. Output Contract

`binary_classification_metrics` returns a JSON-serializable mapping with:

- `schema`: `indicdeepguard_binary_metrics_v1`;
- `metric_definitions_version`, `positive_class`, `threshold`, `sample_count`, `class_distribution`;
- `confusion_matrix` (`true_positive`, `true_negative`, `false_positive`, `false_negative`);
- `metrics` (rounded to 8 decimals), `metric_status`, `undefined_metrics`, `undefined_reasons`;
- `threshold_metrics` and `ranking_metrics` lists;
- `threshold_policy` and `claim_boundary`.

Accuracy alone is never reported: the full set is always returned.

## 6. Validation

Rejected with `MetricError`: empty inputs, length mismatch, non-binary labels, non-finite scores, and scores outside `[0, 1]` (i.e. unconverted logits).

## 7. Claim Boundary

Metrics describe caller-supplied labels and scores for one evaluation set. They are not evidence of generalization, and no metric is a substitute for an authorized held-out evaluation.
