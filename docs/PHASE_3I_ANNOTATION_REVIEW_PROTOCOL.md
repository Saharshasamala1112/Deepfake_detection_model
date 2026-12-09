# Phase 3I — Annotation Review Protocol

**Status:** IMPLEMENTED AND TESTED (software protocol only)  
**Date:** 2026-12-09

## 1. Purpose

Define how temporal annotations move from raw annotation to reviewed, adjudicated evidence, and what can and cannot be concluded from multiple annotators. This protocol separates **annotation quality** from **model performance**: a well-reviewed annotation set says nothing about a detector's accuracy.

## 2. Review Statuses

| Status | Meaning | Blocks readiness stage F |
|---|---|---|
| `unreviewed` | No review has happened | yes |
| `reviewed` | A reviewer examined it but did not approve | yes |
| `approved` | Reviewer accepted it | no |
| `rejected` | Reviewer rejected it | yes |
| `ambiguous` | Evidence is insufficient to decide | yes |
| `requires_adjudication` | Annotators or reviewers disagree | yes |

Statuses apply at the document level (`review_status`) and optionally per interval. Stage F requires **approved** at the document level and no non-approved explicit interval status. "Reviewed but not approved" is not a pass.

## 3. Lifecycle

1. Annotator produces a document with `annotator_id`, `annotated_at`, `annotation_source` and per-interval evidence references.
2. A reviewer sets `review_status` (document and optionally per interval).
3. Rejected or ambiguous annotations are either corrected by a new annotation revision or escalated to adjudication.
4. Adjudication resolves conflicting overlaps and labels; the result is recorded as approved with an adjudication note in the evidence reference (opaque token).
5. Only approved annotations can feed leakage checks and readiness gates.

Revisions are new documents with new `annotation_id` values. History is never rewritten in place.

## 4. Deterministic Multi-Annotation Comparison

`compare_annotation_sets(reference, candidate, iou_threshold=0.5)`:

1. Compute IoU for every pair of intervals with the same boundary convention.
2. Sort pairs by descending IoU, then reference index, then candidate index.
3. Greedily match one-to-one.
4. Report matched pairs (with start/end deltas and label agreement), missing reference IDs, extra candidate IDs, mean matched IoU and label agreement count.

This is deterministic for identical inputs and never invents a match below the threshold.

## 5. Temporal Metrics

| Metric | Definition here | Status |
|---|---|---|
| Interval IoU | `intersection / union` of numeric ranges | IMPLEMENTED |
| Mean matched IoU | Mean over one-to-one matches | IMPLEMENTED |
| Boundary disagreement | `candidate start - reference start`, `candidate end - reference end` | IMPLEMENTED |
| Label disagreement | Per matched pair | IMPLEMENTED |
| Missing / extra intervals | Unmatched IDs | IMPLEMENTED |
| Inter-annotator agreement statistics (e.g. kappa) | Requires independent real annotators | NOT IMPLEMENTED |
| Model localization metrics | Requires authorized predictions and ground truth | NOT IMPLEMENTED |

Zero-length ranges (single instants) have IoU `1.0` only when identical and `0.0` otherwise. Mixed `inclusive`/`half_open` conventions are rejected rather than compared.

## 6. What Must Not Be Claimed

- No inter-annotator reliability claim without independent real annotations.
- No agreement score is a model metric.
- No review status proves that an annotation is correct; it records a process.
- Synthetic fixtures in tests are software fixtures, never annotator evidence.

## 7. Review Evidence Requirements

For stage F to pass:

- every document has `review_status = approved`;
- every explicit interval review status is `approved`;
- no interval is left in `ambiguous` or `requires_adjudication`.

Missing review evidence (an absent or invalid status) is a schema error, not a pass.

## 8. Limitations

- Review quality depends on human process that software cannot verify.
- The comparison uses interval IoU only; it does not evaluate label taxonomy correctness.
- No adjudication UI or workflow exists; only the data contract and checks do.
