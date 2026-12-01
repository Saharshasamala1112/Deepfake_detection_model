# IndicDeepGuard Phase 2 — Research Evaluation Protocol

**Status: IMPLEMENTED AND TESTED** (protocol builders and synthetic-fixture
checks).  
**Research evaluation: BLOCKED** — no authorised real labelled holdout exists.

This document defines how future evaluations must be prepared. It does not
train a model, compute metrics or claim generalization.

---

## 1. Claim boundary

The following claims are explicitly **not** made:

- research-grade accuracy, precision, recall, F1, AUC or calibration
- cross-dataset generalization
- Telugu deepfake detection
- audio deepfake detection
- multimodal detection
- production readiness

Every protocol report sets `metrics: null` and includes a `claim_scope` string.

---

## 2. Split invariants

All generated splits enforce:

- deterministic assignment for a fixed seed
- explicit opaque group metadata; missing groups block unless the caller
  explicitly requests `allow_unknown_groups`
- duplicate SHA-256 hashes are kept in one indivisible unit
- `UNKNOWN` labels are blocked
- identity, speaker, source-video, split-group and hash overlaps are detected
- hard overlaps are treated as errors, not warnings
- class distribution is recorded for each split
- each final train/validation/test split must contain both `real` and `fake`

Random sample-level splitting is never introduced silently. `group_policy=none`
is only available in the Phase 1 splitter and emits an explicit warning.

---

## 3. Scenarios

| Scenario | Purpose | Policy | Current status |
|---|---|---|---|
| `in_domain` | Group-disjoint split within one source | `identity` | `IMPLEMENTED AND TESTED` on synthetic fixtures; real data `BLOCKED` |
| `cross_dataset` | Hold out an entire `dataset_source` | `split_group` | `IMPLEMENTED AND TESTED` on synthetic fixtures; real data `BLOCKED` |
| `cross_manipulation` | Hold out one explicit fake `manipulation_type` | `identity` | `IMPLEMENTED AND TESTED` on synthetic fixtures; real data `BLOCKED` |
| `telugu_holdout` | Separate Telugu-only protocol | `identity` | `IMPLEMENTED AND TESTED` as software; real evaluation `BLOCKED` |
| `speaker_disjoint_audio` | Speaker-disjoint audio protocol | `speaker` | `IMPLEMENTED AND TESTED` as protocol; audio model `NOT IMPLEMENTED` |
| `audio_video_pair_integrity` | Verify paired audio/video provenance | `split_group` check | `IMPLEMENTED AND TESTED` on synthetic fixtures; real pairs `BLOCKED` |

---

## 4. In-domain protocol

Uses `split_manifest(..., group_policy="identity")`. It is appropriate only for
a single authorised dataset where identities are known and disjoint.

```bash
python -m data_engineering.cli protocol \
  --manifest /path/to/manifest.jsonl \
  --base-dir /path/to/dataset \
  --scenario in_domain \
  --seed 42 \
  --output /path/to/in_domain_protocol.json \
  --force
```

---

## 5. Cross-dataset protocol

Requires at least two explicit `dataset_source` values. The lexicographically
last source is deterministically held out as test. Training/validation records
come only from the other sources.

Additional checks:

- no `dataset_source` overlap between train/validation and test
- no identity, speaker, source-video, split-group or hash overlap
- both classes in each final split

This protocol supports a cross-dataset **evaluation plan**, not a claim that the
model generalizes. Such a claim requires an actual evaluation on real held-out
data.

---

## 6. Cross-manipulation protocol

Requires at least two explicit fake `manipulation_type` values. The last type is
held out. All records sharing an `identity_id` with the held-out fake records
move to test, including their real samples, so no identity crosses splits.

Training/validation records come from remaining identities and never contain
the held-out manipulation type. Labels and manipulation types are taken from
explicit annotations only.

---

## 7. Telugu holdout protocol

Filters `language="te"`, applies Swecha safeguards where relevant, excludes
non-Telugu records and prepares a group-disjoint split. It returns:

```json
{
  "metrics": null,
  "metrics_note": "This builder prepares a protocol; it does not compute metrics."
}
```

Telugu results must not be mixed into non-Indic aggregates. See
`docs/SWECHA_DATA_GOVERNANCE.md`.

---

## 8. Speaker-disjoint audio protocol

Requires explicit `speaker_id` for every audio record. It prepares a
speaker-disjoint split only. This repository has **no audio model**; therefore
this protocol must not be described as audio deepfake detection.

---

## 9. Audio-video pair integrity

A pair is valid when:

- a `multimodal` record supplies explicit `audio_path` and `video_path`, or
- one `audio` and one `video` record share an explicit `av_pair_id`

Both sides must agree on `label`, `manipulation_type`, `identity_id`,
`speaker_id` and `original_source_id`. Referenced files must exist when a
base directory is supplied. Duplicate pair IDs, missing paths, mismatched
fields, unpaired audio/video records and manifests with **no explicit pairs**
all block the check. An empty pair list is never reported as a successful
integrity verification.

```bash
python -m data_engineering.cli protocol \
  --manifest /path/to/multimodal_manifest.jsonl \
  --base-dir /path/to/dataset \
  --scenario audio_video_pair_integrity \
  --output /path/to/pair_integrity.json \
  --force
```

This is a provenance check, not a multimodal detector.

---

## 10. Consolidated report

```bash
python -m data_engineering.cli research-report \
  --manifest /path/to/manifest.jsonl \
  --base-dir /path/to/dataset \
  --seed 42 \
  --output /path/to/research_readiness.json \
  --force
```

The report combines registry status, governance classification, all six
protocols and training readiness. With the current checkout its status is
`BLOCKED`.

---

## 11. Required evidence before any future result

1. Authorised local data with accepted terms recorded by the user.
2. Registry entries updated from `BLOCKED` to a truthful final status.
3. Governance report with `research_eligible` samples and zero unresolved
   blockers for the evaluated subset.
4. Protocol reports with `status=COMPLETED`, no hard leakage warnings and
   both classes in every split.
5. A separately approved training/evaluation run that never overwrites
   `best_model.pth` or `training/model.pth`.
6. Metrics reported only for the actual evaluated dataset and split.
