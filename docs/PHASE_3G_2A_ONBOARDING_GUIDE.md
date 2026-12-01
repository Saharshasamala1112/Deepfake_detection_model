# Phase 3G.2A — DFDC Preview Onboarding Guide

**Status:** readiness tooling implemented; real onboarding `BLOCKED`.  
**Rule:** the user supplies every fact. This workflow performs no download, no AWS/IAM action, no terms acceptance, no owner contact, no upload, no authorization creation, no training and no checkpoint write.

This guide uses only the authoritative facts in [`docs/PHASE_3G_2A_DFDC_SPECIFICATION.md`](PHASE_3G_2A_DFDC_SPECIFICATION.md). DFDC Preview is a separate 5K-video release and is not interchangeable with the 124K-video full DFDC competition dataset.

---

## 1. Exact inputs the user must supply

| # | Input | Required form | Why it is required |
|---|---|---|---|
| 1 | Authorized local Preview root | Directory with root-level `dataset.json`, passed with `--root` or set in `INDICDEEPGUARD_DFDC_PREVIEW_ROOT` | Discovery checks only explicit arguments, that environment variable and approved registry paths. |
| 2 | Opaque dataset version | `--dataset-version OWNER_VERSION_TOKEN` | Identifies the specific local copy; no release version is guessed. |
| 3 | Per-file annotations | JSONL, JSON list or JSON object keyed by relative file path | Labels, method names, identity/source relationships, licence, consent, provenance and grouping are never inferred. |
| 4 | Owner-supplied authorization evidence | JSON file passed with `--authorization-path` | Records the user's own terms review and permitted-use scope. The workflow only summarizes it. |
| 5 | Provenance and consent package | Explicit fields in annotations and evidence | Published actor agreements do not establish a locally verified consent record. |
| 6 | Reviewed registry update | Manual change to the `dfdc-preview` entry only after independent review | The entry remains `BLOCKED`; the agent does not promote it. |
| 7 | Protected group-disjoint split | `dfdc-split` output or an independently reviewed equivalent | Target/swapped identities and source-video derivatives must stay in one split. |
| 8 | Versioned `VisualExperimentConfig` and scoped written `TrainingAuthorization` | Separate artifacts matching dataset, split, model and experiment IDs | Training is never automatic or implied by onboarding. |

The current checkout supplies **none** of inputs 1–8 for real data. Only synthetic software fixtures exist in tests.

---

## 2. Local discovery scope

The adapter checks, in order:

1. an explicit `--root`;
2. `INDICDEEPGUARD_DFDC_PREVIEW_ROOT`;
3. paths listed in the `dfdc-preview` registry entry.

It never walks the filesystem looking for likely dataset folders.

| Status | Meaning |
|---|---|
| `NOT_PRESENT` | No configured path exists. |
| `PRESENT_BUT_INVALID` | A configured path exists but has no recognized root-level `dataset.json` with `train` and `test` objects. |
| `PRESENT_GOVERNANCE_BLOCKED` | A recognized layout exists, but the registry/governance evidence is not ready. |
| `PRESENT` | A recognized layout exists and the supplied in-memory registry evidence is ready. The committed entry is still `BLOCKED`. |

---

## 3. Annotation contract

Each annotation identifies one video by `file_path` or `relative_path`, normalized with `/` separators and relative to the dataset root. Values below are placeholders, not real dataset metadata.

```json
{
  "file_path": "videos/<swapped_id>_<target_id>_<target_video_id>_<clip_id>.mp4",
  "label": "fake",
  "manipulation_type": "METHOD_A",
  "identity_id": "OWNER_OPAQUE_TARGET_ID",
  "swapped_identity_id": "OWNER_OPAQUE_SWAPPED_ID",
  "original_source_id": "OWNER_OPAQUE_TARGET_VIDEO_ID",
  "source_video_id": "OWNER_OPAQUE_TARGET_VIDEO_ID",
  "target_video_id": "OWNER_OPAQUE_TARGET_VIDEO_ID",
  "clip_id": "OWNER_OPAQUE_CLIP_ID",
  "split_assignment": "train",
  "split_group": "OWNER_OPAQUE_GROUP_TOKEN",
  "license": "OWNER_RECORDED_LICENSE",
  "consent_status": "OWNER_RECORDED_CONSENT_STATUS",
  "collection_source": "OWNER_RECORDED_SOURCE",
  "dataset_version": "OWNER_VERSION_TOKEN",
  "annotation_provenance": "OWNER_SUPPLIED_ANNOTATION_REFERENCE",
  "target_sequence_id": "OWNER_OPAQUE_TARGET_ID",
  "official_filename": "<swapped_id>_<target_id>_<target_video_id>_<clip_id>.mp4",
  "metadata": {
    "owner_note": "Explicit metadata supplied by the data owner"
  }
}
```

For a real video use `label: "real"`, `manipulation_type: "NOT_APPLICABLE"` and `swapped_identity_id: "NOT_APPLICABLE"`. Real and fake entries still require explicit target identity, target-video and clip IDs. See [`docs/PHASE_3G_2A_METADATA_PROTOCOL.md`](PHASE_3G_2A_METADATA_PROTOCOL.md) for every field and rejection rule.

---

## 4. Authorization evidence contract

The adapter records owner-supplied evidence; it never performs acceptance.

```json
{
  "evidence_id": "OWNER_EVIDENCE_TOKEN",
  "source_url": "https://ai.meta.com/datasets/dfdc/",
  "terms_url": "OWNER_RECORDED_TERMS_URL",
  "accepted_by": "OWNER_OPAQUE_TOKEN",
  "accepted_at_utc": "2026-11-29T00:00:00Z",
  "permitted_use": "OWNER_RECORDED_PERMITTED_USE_SCOPE",
  "local_copy_recorded": true,
  "software_test_only": false,
  "notes": "Owner-recorded evidence; agent did not accept terms"
}
```

`software_test_only: true` or missing required fields yields `SOFTWARE_TEST_ONLY` or `INCOMPLETE`; such evidence can never support research use.

---

## 5. Read-only onboarding commands

Set paths explicitly:

```bash
export INDICDEEPGUARD_DFDC_PREVIEW_ROOT="/absolute/path/to/authorized/DFDC Preview"
export DFDC_ANNOTATIONS="/absolute/path/to/owner_annotations.jsonl"
export DFDC_AUTHORIZATION="/absolute/path/to/owner_authorization_evidence.json"
export DFDC_VERSION="OWNER_VERSION_TOKEN"
export DFDC_OUTPUT="/tmp/opencode/phase3g2a_dfdc_preview"
```

### 5.1 Discover and map

```bash
python -m data_engineering.cli dfdc-discover \
  --root "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --annotation-path "$DFDC_ANNOTATIONS" \
  --authorization-path "$DFDC_AUTHORIZATION" \
  --dataset-version "$DFDC_VERSION" \
  --output-dir "$DFDC_OUTPUT" \
  --force
```

Outputs:

- `dfdc_discovery.json` — discovery status, layout checks, official-metadata summary, authorization-evidence summary, errors and warnings.
- `dfdc_preview_manifest.jsonl` — a candidate schema `1.0` manifest written only from validated explicit annotations. It does not authorize research.

Exit `0` means mapping succeeded. Exit `2` means discovery or mapping was blocked.

### 5.2 Audit inventory, governance and training readiness

```bash
python -m data_engineering.cli dfdc-audit \
  --manifest "$DFDC_OUTPUT/dfdc_preview_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --root "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --authorization-path "$DFDC_AUTHORIZATION" \
  --output-dir "$DFDC_OUTPUT" \
  --force
```

Output: `dfdc_onboarding_audit.json`. It combines file hashes, duplicate/contradiction checks, official train/test overlap, governance classification, registry blockers and the existing Phase 3B dataset gate. It is expected to return exit `2` while the registry entry is `BLOCKED`.

### 5.3 Extract bounded, versioned frames

```bash
python -m data_engineering.cli dfdc-frames \
  --manifest "$DFDC_OUTPUT/dfdc_preview_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --output-dir "$DFDC_OUTPUT/frames" \
  --max-frames 8 \
  --start-fraction 0.0 \
  --end-fraction 1.0 \
  --image-format png \
  --version dfdc_preview_frame_v1 \
  --force
```

Outputs: `frames_config.json`, `frame_report.json`, `frame_manifest.jsonl` and versioned image directories. See [`docs/PHASE_3G_2A_VIDEO_FRAME_PROTOCOL.md`](PHASE_3G_2A_VIDEO_FRAME_PROTOCOL.md).

### 5.4 Create a leakage-checked split

```bash
python -m data_engineering.cli dfdc-split \
  --manifest "$DFDC_OUTPUT/dfdc_preview_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --output-dir "$DFDC_OUTPUT/splits" \
  --ratios 0.7 0.15 0.15 \
  --seed 42 \
  --group-policy source_video \
  --force
```

Outputs: `train_manifest.jsonl`, `val_manifest.jsonl`, `test_manifest.jsonl`, `split_report.json` and `dfdc_split_leakage.json`. `dfdc-split` has no unknown-group escape hatch: missing source-video/identity grouping blocks the split.

### 5.5 Report full readiness without training

```bash
python -m data_engineering.cli dfdc-readiness \
  --manifest "$DFDC_OUTPUT/dfdc_preview_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --root "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --authorization-path "$DFDC_AUTHORIZATION" \
  --split-dir "$DFDC_OUTPUT/splits" \
  --split-reference "$DFDC_OUTPUT/splits/split_report.json" \
  --experiment-config "/absolute/path/to/visual_experiment_config.json" \
  --output "$DFDC_OUTPUT/dfdc_readiness.json" \
  --force
```

The report joins dataset readiness with the existing experiment gate. Omitting `--experiment-config` is safe and remains explicitly blocked. No `TrainingAuthorization` is created.

---

## 6. What the workflow will not do

- No download, scraping, login, AWS/IAM action, form submission or owner contact.
- No terms acceptance, permission claim or registry promotion.
- No modification of original videos or metadata files.
- No extraction of every frame; sampling is bounded and versioned.
- No synthetic substitution for absent real data.
- No inference of label, identity, consent, licence, provenance, language or speaker.
- No use of full DFDC metadata, methods or counts as Preview evidence.
- No weakening of manifest `1.0`, registry/governance `2.0`, leakage checks or gates.
- No `TrainingAuthorization` generation, optimizer step, held-out evaluation, benchmark metric or protected checkpoint write.

---

## 7. Next step after a clean audit

Only after the user has independently reviewed the evidence, updated the registry, protected the holdout and supplied a scoped written authorization should a separate versioned experiment be checked with the existing `core.experiments.gate.check_experiment_gate`. Passing documentation gates still does not establish accuracy or research validity.

See [`docs/PHASE_3G_2A_GOVERNANCE_AUDIT.md`](PHASE_3G_2A_GOVERNANCE_AUDIT.md) and [`docs/PHASE_3G_EXPERIMENT_PROTOCOL.md`](PHASE_3G_EXPERIMENT_PROTOCOL.md).
