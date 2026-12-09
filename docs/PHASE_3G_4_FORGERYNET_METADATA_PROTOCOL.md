# Phase 3G.4 — ForgeryNet Metadata Protocol

**Scope:** read-only mapping of an explicitly annotated local ForgeryNet copy to manifest schema `1.0`.  
**Rule:** every governance-relevant value must be supplied. The adapter cross-checks explicit sources; it never fills gaps by inference.

This protocol implements the dataset fact in [`PHASE_3G_4_FORGERYNET_SPECIFICATION.md`](PHASE_3G_4_FORGERYNET_SPECIFICATION.md) and the input contract in [`PHASE_3G_4_FORGERYNET_ACCESS_GUIDE.md`](PHASE_3G_4_FORGERYNET_ACCESS_GUIDE.md).

---

## 1. Two explicit sources

| Source | Supplies | Cannot supply |
|---|---|---|
| Official list files (`Train/list_*.txt` and the other documented `*list*` files, plus the documented `Train/images`, `Train/videos` and `Train/spatial_localize` trees) | Binary, triple and 16-class labels; split assignment; original-source relationship; filename identifiers | Licence, consent, collection source, provenance, opaque dataset version, split group, identity |
| Owner annotation file | Identity, manipulation method, licence, consent, collection source, provenance, version, split group, source-video relationships | Authority to accept terms or create a `TrainingAuthorization` |

If either source is missing, the sample is skipped with an actionable error. A mismatch is rejected, not repaired.

---

## 2. Recognized annotation fields

The adapter accepts JSONL, a JSON list of objects, or a JSON object keyed by relative path. Each annotation must include all of:

`modality`, `label`, `official_binary_label`, `official_triple_label`, `official_16cls_label`, `manipulation_type`, `identity_id`, `original_source_id`, `split_assignment`, `split_group`, `license`, `consent_status`, `collection_source`, `dataset_version`, `annotation_provenance`, `official_annotation_file`, `official_annotation_line`.

Optional fields: `file_path`, `relative_path`, `source_video_id` (required when `modality` is `video`), and `metadata`.

Rules:

- `file_path` and `relative_path`, when both are present, must normalize to the same safe relative path.
- `modality` must be `image` or `video`; video samples additionally require an explicit `source_video_id`.
- `label` and `official_binary_label` must resolve to the same value (`REAL`/`FAKE`). A conflict skips the sample.
- `manipulation_type` must be `NOT_APPLICABLE` for real samples and an explicit opaque token for fake samples. A fake sample without a traceable method is skipped.
- `dataset_version` must be an opaque identifier token consistent across the copy; it is compared against any caller-declared version.
- `metadata` must be an object and cannot override controlled fields (see section 3).

---

## 3. Controlled fields and reserved metadata keys

The adapter writes a controlled mapping into each manifest record's `metadata` object:

`adapter`, `label_source`, `relative_path`, `official_annotation_file`, `official_annotation_line`, `official_filename`, `official_binary_label`, `official_triple_label`, `official_16cls_label`, `split_assignment`, `source_video_id`, `annotation_provenance`, `dataset_version`, `base_dir`.

The owner-supplied `metadata` object may add non-reserved notes, but any overlap with the controlled keys above is rejected rather than merged or overridden.

---

## 4. Cross-checks performed

For each official entry and the matching annotation, the adapter requires agreement on:

1. Normalized label, resolved through the official binary class label.
2. Manipulation method, including the `NOT_APPLICABLE` sentinel for real samples.
3. Filename agreement with the official list line.
4. Final three official labels — binary, triple and 16-class — as declared by the named official line.
5. Video source-video identifier and split assignment consistency.
6. Dataset version consistency and opaque-token validity.

The adapter reads the named official list line and compares filename and final three labels. Image lines are checked as `<name> <binary> <triple> <16cls>`; video lines are checked as `<segmentation length> <name> [segmentation info]* <binary> <triple> <16cls>`. A conflict skips the sample with an explicit error; no label is guessed.

Global metadata errors (for example, an annotation referencing an unmatched file) prevent all records.

---

## 5. Manifest mapping

Each accepted sample becomes one schema `1.0` record:

| Manifest field | Source |
|---|---|
| `schema_version` | `1.0` |
| `sample_id` | Deterministic opaque token `FORGERYNET_<token>_<L/R>`, derived from relative path plus file hash |
| `file_path` | Safe relative path resolved under the explicit root |
| `modality` | `image` or `video` |
| `label` | Explicit owner label, cross-checked with the official binary label |
| `manipulation_type` | Explicit owner manipulation token, cross-checked with the official method |
| `dataset_source` | `forgerynet` |
| `original_source_id` | Official original-source identifier |
| `identity_id` | Explicit owner identity token |
| `speaker_id` | `NOT_APPLICABLE` (no speaker claim is made) |
| `language`, `dialect` | `UNKNOWN` |
| `license`, `consent_status`, `collection_source`, `split_group` | Explicit owner annotation |
| `file_hash` | SHA-256 of the local file |
| `metadata` | Controlled mapping plus owner non-reserved annotation notes |

All records are passed through the existing `validate_record` contract. No competing schema is introduced.

---

## 6. Split-group policy

The default recommended group policy is `source_video`, keeping the original target video and all swaps derived from it together. Target and swapped identity tokens are preserved for identity-level overlap checks.

Official `Train`/`Validation`/`Test` assignments are recorded and audited separately. An identity appearing in more than one assignment is reported as an overlap and blocks training readiness instead of being silently reassigned.

---

## 7. Provenance, consent and authorization boundary

- Actor-agreement facts in the official paper are context, not a locally verified consent package.
- `consent_status: NOT_APPLICABLE` is a sentinel, not consent.
- `license` values are recorded verbatim and never interpreted or accepted here.
- `annotation_provenance` and `dataset_version` are required opaque tokens.
- Owner authorization evidence is summarized. `SOFTWARE_TEST_ONLY`, `INCOMPLETE` or invalid evidence can never support research.

---

## 8. Localization annotation readiness

ForgeryNet documents spatial and temporal localization tasks, but this phase did not implement localization annotation mapping.

| Readiness item | Status |
|---|---|
| Declared localization-related metadata keys per category | Reported from caller-supplied annotations; unset keys are gaps |
| Spatial manipulation masks (`spatial_manipulation_masks`) | Reported; a caller-declared mask path or key is required before use |
| Image localization annotations (`image_localization_annotations`) | Reported; explicit bounding-box or segmentation declarations are required before use |
| Temporal localization | Reported via source-video identifiers and segmentation metadata; no timestamp convention is invented here |
| Documented spatial directories | Reported from the documented `Train/spatial_localize` layout, when present |

Readiness is reported per annotation kind. The existing localization capability report is reused; no learned-localization performance claim is made, and synthetic fixtures are never localization evidence.

See [`PHASE_3G_4_FORGERYNET_ACCESS_GUIDE.md`](PHASE_3G_4_FORGERYNET_ACCESS_GUIDE.md) for the full per-file annotation contract and [`PHASE_3G_4_FORGERYNET_INTEGRITY_REPORT.md`](PHASE_3G_4_FORGERYNET_INTEGRITY_REPORT.md) for integrity findings.

---

## 9. Status boundary

Metadata and cross-check tooling: IMPLEMENTED AND TESTED for synthetic fixtures. Real-copy annotation mapping: BLOCKED until an authorized local copy with authoritative list files and owner annotations exists.
