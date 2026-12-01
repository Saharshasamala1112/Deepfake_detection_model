# Phase 3G.1 — FaceForensics++ Onboarding Guide

**Status:** readiness tooling `IMPLEMENTED AND TESTED`; real onboarding `BLOCKED`.  
**Rule:** the user supplies every fact. This workflow performs no download, no licence acceptance, no owner contact, no upload, no training and no checkpoint write.

This guide uses only the contracts verified in [`docs/PHASE_3G_1_FACEFORENSICS_SPECIFICATION.md`](PHASE_3G_1_FACEFORENSICS_SPECIFICATION.md). It does not claim that a local copy exists or that research use is permitted.

---

## 1. Exact inputs the user must supply

| # | User-supplied input | Required form | Why it is required |
|---|---|---|---|
| 1 | Authorized local dataset root | Directory containing `original_sequences/` and `manipulated_sequences/`, supplied with `--root` or `INDICDEEPGUARD_FACEFORENSICS_ROOT` | Discovery checks only explicitly configured paths. |
| 2 | Explicit dataset identity and version | Opaque version token passed with `--dataset-version`, plus the existing registry entry | Prevents an invented dataset identity or release. |
| 3 | Per-file annotations | JSONL (or JSON object/list) with the fields listed in section 2 | Labels, relationships and grouping are never inferred from filenames. |
| 4 | Owner-supplied authorization evidence | JSON file passed with `--authorization-path` | Records user-side terms acceptance and permitted-use scope. The workflow only summarizes it. |
| 5 | Provenance and consent evidence | Values inside the annotations and authorization evidence | Governance cannot be weakened by missing metadata. |
| 6 | Registry update | Manual, reviewed edit of `data_engineering/dataset_registry.json` after evidence is verified | The FaceForensics++ entry must remain `BLOCKED` until a human accepts responsibility. |
| 7 | Protected group-disjoint split reference | Generated ff-split outputs or an independently reviewed equivalent | Original and manipulated derivatives of one source video must stay together. |
| 8 | Scoped written `TrainingAuthorization` and versioned `VisualExperimentConfig` | Separate approval artifact matching the exact experiment id, model id and dataset version | Training is never automatic or implied by onboarding. |

The current checkout supplies **none** of inputs 1–8 for real data. Only synthetic software fixtures exist.

---

## 2. Annotation file contract

Each line of a JSONL annotation file must identify one media file by `file_path` or `relative_path`, normalized with `/` separators and relative to the dataset root. Values in the example below are placeholders, not real dataset metadata.

```json
{
  "file_path": "original_sequences/youtube/c23/videos/<target_sequence>.mp4",
  "label": "real",
  "manipulation_type": "NOT_APPLICABLE",
  "identity_id": "OWNER_OPAQUE_ID_TARGET",
  "speaker_id": "NOT_APPLICABLE",
  "language": "UNKNOWN",
  "dialect": "UNKNOWN",
  "license": "OWNER_RECORDED_LICENSE",
  "consent_status": "NOT_APPLICABLE",
  "collection_source": "OWNER_RECORDED_SOURCE",
  "original_source_id": "OWNER_OPAQUE_SEQUENCE_TOKEN",
  "source_video_id": "OWNER_OPAQUE_VIDEO_TOKEN",
  "split_group": "OWNER_OPAQUE_GROUP_TOKEN",
  "dataset_version": "OWNER_VERSION_TOKEN",
  "annotation_provenance": "OWNER_SUPPLIED_ANNOTATION_REFERENCE",
  "target_sequence_id": "<target_sequence>",
  "metadata": {
    "owner_note": "Explicit metadata supplied by the data owner"
  }
}
```

For a manipulated file:

```json
{
  "file_path": "manipulated_sequences/Deepfakes/c23/videos/<target>_<source>.mp4",
  "label": "fake",
  "manipulation_type": "DEEPFAKES",
  "identity_id": "OWNER_OPAQUE_ID_TARGET",
  "original_source_id": "OWNER_OPAQUE_SEQUENCE_TOKEN",
  "source_video_id": "OWNER_OPAQUE_VIDEO_TOKEN",
  "split_group": "OWNER_OPAQUE_GROUP_TOKEN",
  "target_sequence_id": "<target>",
  "dataset_version": "OWNER_VERSION_TOKEN",
  "annotation_provenance": "OWNER_SUPPLIED_ANNOTATION_REFERENCE",
  "license": "OWNER_RECORDED_LICENSE",
  "consent_status": "OWNER_RECORDED_CONSENT_STATUS",
  "collection_source": "OWNER_RECORDED_SOURCE"
}
```

Rules enforced by the adapter:

- `label` must be `real` or `fake`.
- Real files require `manipulation_type: NOT_APPLICABLE`.
- Fake files require an explicit recognized manipulation token such as `DEEPFAKES`, `FACE2FACE`, `FACESWAP`, `NEURALTEXTURES`, `FACESHIFTER` or `DEEPFAKE_DETECTION`.
- `target_sequence_id` must match the parsed official filename relationship for the folder role.
- `source_sequence_id` is recorded from the parsed filename relationship. It is relationship metadata, not a licence or identity claim.
- All identity, source-video and split-group values must be opaque tokens or explicit manifest sentinels where the schema permits them.
- Unknown directories, compression levels, methods, modalities or annotation fields are rejected or ignored conservatively; nothing is guessed.

---

## 3. Authorization evidence file contract

The adapter records owner-supplied evidence; it never performs acceptance.

```json
{
  "evidence_id": "OWNER_EVIDENCE_TOKEN",
  "source_url": "https://github.com/ondyari/FaceForensics",
  "terms_url": "http://kaldir.vc.in.tum.de/faceforensics_tos.pdf",
  "accepted_by": "OWNER_OPAQUE_TOKEN",
  "accepted_at_utc": "2026-11-29T00:00:00Z",
  "permitted_use": "OWNER_RECORDED_PERMITTED_USE_SCOPE",
  "local_copy_recorded": true,
  "software_test_only": false,
  "notes": "Owner-recorded evidence; agent did not accept terms"
}
```

If `software_test_only` is `true`, or required fields are missing, the evidence is reported as `SOFTWARE_TEST_ONLY` or `INCOMPLETE` and can never support research use.

---

## 4. Read-only onboarding commands

Set paths explicitly. The workflow never searches the wider filesystem.

```bash
export INDICDEEPGUARD_FACEFORENSICS_ROOT="/absolute/path/to/authorized/FaceForensics++"
export FF_ANNOTATIONS="/absolute/path/to/owner_annotations.jsonl"
export FF_AUTHORIZATION="/absolute/path/to/owner_authorization_evidence.json"
export FF_VERSION="OWNER_VERSION_TOKEN"
export FF_OUTPUT="/tmp/opencode/phase3g1_faceforensics"
```

### 4.1 Discover and map

```bash
python -m data_engineering.cli ff-discover \
  --root "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --annotation-path "$FF_ANNOTATIONS" \
  --authorization-path "$FF_AUTHORIZATION" \
  --dataset-version "$FF_VERSION" \
  --media-subdir videos \
  --modality video \
  --output-dir "$FF_OUTPUT" \
  --force
```

Outputs:

- `ff_discovery.json` — discovery status, layout checks, authorization-evidence summary and errors.
- `faceforensics_manifest.jsonl` — written only when annotated samples validate. It remains a candidate manifest; it does not authorize research.

Exit code `0` means mapping succeeded. Exit code `2` means the command was blocked and no manifest was written.

### 4.2 Audit inventory, governance and training readiness

```bash
python -m data_engineering.cli ff-audit \
  --manifest "$FF_OUTPUT/faceforensics_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --root "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --authorization-path "$FF_AUTHORIZATION" \
  --output-dir "$FF_OUTPUT" \
  --force
```

Output: `ff_onboarding_audit.json`. It combines inventory integrity, governance classification, registry blockers and the existing Phase 3B dataset gate. The audit is expected to return exit code `2` while the registry remains `BLOCKED`.

### 4.3 Extract bounded, versioned frames

```bash
python -m data_engineering.cli ff-frames \
  --manifest "$FF_OUTPUT/faceforensics_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --output-dir "$FF_OUTPUT/frames" \
  --max-frames 8 \
  --start-fraction 0.0 \
  --end-fraction 1.0 \
  --image-format png \
  --version faceforensics_frame_v1 \
  --force
```

Outputs: `frames_config.json`, `frame_report.json`, `frame_manifest.jsonl` and versioned image directories. See [`docs/PHASE_3G_1_VIDEO_FRAME_PROTOCOL.md`](PHASE_3G_1_VIDEO_FRAME_PROTOCOL.md).

### 4.4 Create a leakage-checked split

```bash
python -m data_engineering.cli ff-split \
  --manifest "$FF_OUTPUT/faceforensics_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --output-dir "$FF_OUTPUT/splits" \
  --ratios 0.7 0.15 0.15 \
  --seed 42 \
  --group-policy source_video \
  --force
```

Outputs: `train_manifest.jsonl`, `val_manifest.jsonl`, `test_manifest.jsonl`, `split_report.json` and `ff_split_leakage.json`. `ff-split` deliberately has no `--allow-unknown-groups` option: missing group metadata blocks the split.

A successful split is a tooling artifact only. It does not make the test split a research-grade holdout.

---

## 5. What the workflow will not do

- No download script, form submission, login, scraping or owner contact.
- No licence acceptance or permission claim.
- No modification of original videos or masks.
- No extraction of every frame; sampling is bounded and versioned.
- No synthetic substitution for absent real data.
- No inference of identity, consent, language or labels from filenames or directories.
- No weakening of manifest `1.0`, registry/governance `2.0`, leakage checks or gates.
- No `TrainingAuthorization` generation.
- No optimizer step, held-out evaluation, benchmark metric or protected checkpoint write.

---

## 6. Research gate remains separate

After the user has reviewed the outputs, updated the registry, protected the holdout and supplied a scoped written authorization, a separate versioned `VisualExperimentConfig` and `TrainingAuthorization` must be checked with the existing `core.experiments.gate.check_experiment_gate`. Passing documentation gates still does not establish accuracy or research validity.

See [`docs/PHASE_3G_EXPERIMENT_PROTOCOL.md`](PHASE_3G_EXPERIMENT_PROTOCOL.md) and [`docs/PHASE_3G_1_GOVERNANCE_AUDIT.md`](PHASE_3G_1_GOVERNANCE_AUDIT.md).
