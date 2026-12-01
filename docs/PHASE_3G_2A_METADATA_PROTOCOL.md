# Phase 3G.2A — DFDC Preview Metadata Protocol

**Scope:** read-only mapping of an explicitly annotated local DFDC Preview copy to manifest schema `1.0`.  
**Rule:** every governance-relevant value must be supplied. The adapter cross-checks explicit sources; it never fills gaps by inference.

This protocol implements the root `dataset.json` fact in [`docs/PHASE_3G_2A_DFDC_SPECIFICATION.md`](PHASE_3G_2A_DFDC_SPECIFICATION.md) and the input contract in [`docs/PHASE_3G_2A_ONBOARDING_GUIDE.md`](PHASE_3G_2A_ONBOARDING_GUIDE.md).

---

## 1. Two explicit sources

| Source | Supplies | Cannot supply |
|---|---|---|
| Root `dataset.json` | Video references, split assignment, label, method, target/swapped IDs, target video, clip, augmentation | Licence, consent, collection source, provenance, opaque dataset version, split group |
| Owner annotation file | Licence, consent, collection source, version, provenance, grouping and a second declaration of the same relationships | Authority to accept terms or create a `TrainingAuthorization` |

If either source is missing, the sample is skipped with an actionable error. A mismatch is rejected, not repaired.

---

## 2. Recognized `dataset.json`

The top level must be an object containing exactly `train` and `test`. Each value must be an object whose keys are relative video references. Unknown top-level keys, non-object values and ambiguous duplicate references are rejected.

```json
{
  "train": {
    "videos/<swapped>_<target>_<target_video>_<clip>.mp4": {
      "label": "FAKE",
      "method": "METHOD_A",
      "target_identity_id": "OWNER_TARGET_ID",
      "swapped_identity_id": "OWNER_SWAPPED_ID",
      "target_video_id": "OWNER_TARGET_VIDEO_ID",
      "clip_id": "OWNER_CLIP_ID",
      "augmentation": "NONE"
    }
  },
  "test": {}
}
```

### 2.1 Supported official fields

`label`, `manipulation_type`, `method`, `algorithm`, `identity_id`, `target_identity_id`, `target_identity`, `target`, `swapped_identity_id`, `swapped_identity`, `swapped`, `actors`, `source_video_id`, `target_video_id`, `target_video`, `original_video_id`, `original_video`, `clip_id`, `clip`, `augmentation`, `augmentation_type`, `file_path`, `relative_path`, `filename`, `source_reference`.

Any other field is rejected. Aliases that disagree are rejected. `actors`, when present, must be exactly `[swapped_id, target_id]` and must agree with the explicit identity fields.

### 2.2 Supported values

| Field | Accepted values | Notes |
|---|---|---|
| `label` | `REAL`, `FAKE` (case-insensitive) | No filename-derived label. |
| method | `METHOD_A`, `METHOD_B`, aliases `A`/`B`, or `NOT_APPLICABLE` (alias `NONE`) | `REAL` requires `NOT_APPLICABLE`; `FAKE` requires `METHOD_A` or `METHOD_B`. |
| `augmentation` | `NOT_APPLICABLE`, `NONE`, `FPS_15`, `RESOLUTION_QUARTER`, `ENCODING_QUALITY` | Unknown values are rejected. |
| identity/ID tokens | opaque tokens or explicit `NOT_APPLICABLE` for a real swapped identity | Missing or generic values are rejected. |
| video reference | safe relative path under the root | Absolute paths, `..` traversal and ambiguous bare filenames are rejected. |

---

## 3. Annotation file

JSONL, a JSON list of objects, or a JSON object keyed by relative path is accepted. Each annotation must contain all of:

`label`, `manipulation_type`, `identity_id`, `swapped_identity_id`, `original_source_id`, `source_video_id`, `target_video_id`, `clip_id`, `split_assignment`, `split_group`, `license`, `consent_status`, `collection_source`, `dataset_version`, `annotation_provenance`, `target_sequence_id`.

Optional fields: `file_path`, `relative_path`, `official_filename`, `augmentation`, `authorization_id`, `metadata`, `source_reference`.

Rules:

- `file_path` and `relative_path`, when both are present, must normalize to the same safe relative path.
- `NOT_APPLICABLE` is valid for a real entry's `manipulation_type` and `swapped_identity_id`, and for `consent_status`. It is **not** accepted as a substitute for a fake method, fake swapped identity, explicit licence, collection source, version or provenance.
- `metadata` may add non-reserved notes. It cannot override adapter-controlled keys such as `label_source`, `official_label`, `official_method`, `dataset_version`, identity/source IDs or `authorization_id`.
- Duplicate annotations, unsupported fields and annotations without a matching official entry are reported.

---

## 4. Cross-checks performed

For each official entry and matching annotation the adapter requires agreement on:

1. normalized label;
2. normalized manipulation method;
3. target identity (`identity_id` / `target_sequence_id` against `target_identity_id`);
4. swapped identity;
5. original source ID and source-video ID against the official target-video ID;
6. target-video ID and clip ID;
7. official split assignment;
8. optional augmentation;
9. official filename;
10. ordered filename identifiers for fake videos: swapped ID, target ID, target-video ID, clip ID.

The adapter also verifies that the referenced file exists inside the root, computes its SHA-256 hash, and records a single declared dataset version. Conflicting values cause the sample to be skipped; a global metadata error prevents all records.

---

## 5. Manifest mapping

Each accepted video becomes one schema `1.0` record:

| Manifest field | Source |
|---|---|
| `schema_version` | `1.0` |
| `sample_id` | deterministic opaque token derived from relative path plus file hash |
| `file_path` | relative path resolved under the explicit root |
| `modality` | `video` |
| `label` | explicit official label, cross-checked with annotation |
| `manipulation_type` | explicit official method, cross-checked with annotation |
| `dataset_source` | `dfdc_preview`, matched to the `dfdc-preview` registry entry |
| `original_source_id` | official target-video ID |
| `identity_id` | official target identity |
| `speaker_id` | `NOT_APPLICABLE` (no speaker claim is made) |
| `language`, `dialect` | `UNKNOWN` |
| `license`, `consent_status`, `collection_source`, `split_group` | explicit owner annotation |
| `file_hash` | SHA-256 of the local file |
| `metadata` | raw and normalized official values, provenance, version, relationships and non-reserved annotation notes |

All records are passed through the existing `validate_record` contract. No competing schema is introduced.

---

## 6. Split-group policy

The default recommended policy is `source_video`. It keeps the original target video and all swaps derived from it together. Target and swapped identity tokens are preserved for identity-level overlap checks. `dfdc-split` refuses to run with `allow_unknown_groups`; missing source-video/identity metadata blocks a protected split.

Official `train`/`test` assignments are recorded and audited separately. An identity appearing in both assignments is reported as an overlap and blocks training readiness rather than being silently reassigned.

---

## 7. Provenance and consent boundary

- Actor-agreement facts in the official paper are context, not a locally verified consent package.
- `consent_status: NOT_APPLICABLE` is allowed only as an explicit sentinel; it is not treated as consent.
- `license` values are recorded verbatim, never interpreted or accepted.
- `annotation_provenance` and `dataset_version` are required opaque tokens.
- Owner authorization evidence is summarized. `SOFTWARE_TEST_ONLY`, `INCOMPLETE` or `INVALID` evidence can never support research.

---

## 8. Separate dataset identities

| ID | Meaning |
|---|---|
| `dfdc-preview` | This Phase 3G.2A adapter and `BLOCKED` registry entry. |
| `dfdc` | Pre-existing full-DFDC `BLOCKED` stub. It is not modified or used as a Preview alias. |
| `forgerynet` | Separate future integration; no metadata relationship is assumed. |
| `faceforensics++` | Separate Phase 3G.1 adapter and `BLOCKED` entry. |

See [`docs/PHASE_3G_2A_GOVERNANCE_AUDIT.md`](PHASE_3G_2A_GOVERNANCE_AUDIT.md) for how these values feed the gates.
