# Phase 3G.4 — ForgeryNet Read-Only Onboarding Guide

**Verification date:** 2026-12-01  
**Status:** IMPLEMENTED AND TESTED for tooling; BLOCKED for real-data onboarding.

This guide describes what the user must personally supply before ForgeryNet can be considered for research. The workflow never downloads data, accepts terms, creates an account, contacts an owner, trains a model or writes a protected checkpoint. Synthetic fixtures used by tests are software fixtures only and are not ForgeryNet evidence.

---

## 1. Prerequisites the user must supply

1. Personally review the four official sources listed in [`PHASE_3G_4_FORGERYNET_SPECIFICATION.md`](PHASE_3G_4_FORGERYNET_SPECIFICATION.md).
2. Obtain an authorized local copy through the documented public download route and record the exact permitted-use scope.
3. Supply an explicit local root, preferably `INDICDEEPGUARD_FORGERYNET_ROOT`.
4. Supply the official `Train`/`Validation`/`Test` list files belonging to that copy.
5. Supply a caller-verified `sha256` or `md5` integrity manifest for the specific local copy.
6. Supply a per-file owner annotation file naming the exact official list file and line for every sample.
7. Supply labels, manipulation methods, opaque identity/source-group identifiers, source-video identifiers and split assignment explicitly.
8. Supply licence, consent, collection-source, dataset-version and annotation-provenance evidence for that copy.
9. Supply a protected group-disjoint split reference and leakage report.
10. Supply a versioned `VisualExperimentConfig` whose identifiers match the reviewed evidence.
11. Supply scoped written authorization after explicit approval. This workflow never creates one.
12. Obtain independent review before changing the existing `forgerynet` registry entry from `BLOCKED`.

---

## 2. Configure discovery scope

```bash
export INDICDEEPGUARD_FORGERYNET_ROOT="/absolute/path/to/authorized/ForgeryNet"
```

Alternatively pass `--root` to each command. Discovery examines only that argument, the environment variable and registry paths. It does not scan the filesystem. With no root configured, the expected result is `NOT_CONFIGURED`; with a nonexistent root, `NOT_PRESENT`.

---

## 3. Integrity manifest

The file must be supplied by the caller for the exact local copy. No checksum from the project page or `Readme.txt` is hardcoded because the official values conflict.

```json
{
  "algorithm": "sha256",
  "files": {
    "Train/list_train.txt": "<caller-verified sha256>",
    "Train/images/real/real_0001.png": "<caller-verified sha256>",
    "Train/videos/FaceSwap/fake_0001.mp4": "<caller-verified sha256>"
  }
}
```

Only relative paths inside the explicit root are accepted. Absolute paths and `..` traversal are rejected. A missing, unreadable, malformed or mismatched manifest produces `PRESENT_INTEGRITY_BLOCKED`.

---

## 4. Per-file annotations

The adapter accepts JSONL or a JSON list of objects. Each object must include the fields below. `relative_path` may be used instead of `file_path`; if both are present they must agree.

| Field | Requirement |
|---|---|
| `file_path` or `relative_path` | Safe relative path to the media file under the explicit root. |
| `modality` | `image` or `video`. |
| `label` | `real` or `fake`; must agree with `official_binary_label`. |
| `official_binary_label` | `0`/`REAL`/`REAL_0` or `1`/`FAKE`/`FAKE_1`. |
| `official_triple_label` | Exact value declared by the named official list line. |
| `official_16cls_label` | Exact value declared by the named official list line. |
| `manipulation_type` | `NOT_APPLICABLE` for real samples; explicit opaque token for fake samples. |
| `identity_id` | Opaque owner-supplied identity token; never inferred from names. |
| `original_source_id` | Opaque original-source token. |
| `split_assignment` | Explicit official split assignment. |
| `split_group` | Opaque group used for leakage checks. |
| `license` | Explicit licence token for this sample. |
| `consent_status` | `CONSENTED` or `NOT_APPLICABLE`; never inferred. |
| `collection_source` | Explicit provenance token. |
| `dataset_version` | Opaque identifier token, consistent across the copy. |
| `annotation_provenance` | Owner-supplied provenance description. |
| `official_annotation_file` | Safe relative path to a documented `*list*` file inside the root. |
| `official_annotation_line` | Positive integer line number in that file. |
| `source_video_id` | Required when `modality` is `video`. |
| `metadata` | Optional object; cannot override controlled metadata fields. |

The adapter reads the named official line and checks the filename and final three labels. Image lines are checked as `<name> <binary> <triple> <16cls>`; video lines are checked as `<segmentation length> <name> ... <binary> <triple> <16cls>`. A conflict causes the sample to be skipped with an explicit error; no label is guessed.

---

## 5. Access and authorization evidence

Access evidence is optional and caller-supplied. `status` must be `PENDING`, `DENIED` or `GRANTED`, and `source_url` must be one of the four documented official URLs. `PENDING` reports `ACCESS_PENDING`; `DENIED` reports `ACCESS_DENIED`. `GRANTED` is recorded as evidence only and does not create a `TrainingAuthorization`.

```json
{
  "status": "PENDING",
  "evidence_id": "OWNER_ACCESS_RECORD_1",
  "source_url": "https://github.com/yinanhe/ForgeryNet",
  "recorded_by": "OWNER_TOKEN",
  "recorded_at_utc": "2026-12-01T00:00:00Z"
}
```

Authorization evidence uses these optional fields: `evidence_id`, `source_url`, `terms_url`, `accepted_by`, `accepted_at_utc`, `permitted_use`, `local_copy_recorded`, `software_test_only` and `notes`. `software_test_only: true` reports `SOFTWARE_TEST_ONLY` and can never support research. Missing required fields report `INCOMPLETE`; owner-supplied evidence reports `SUPPLIED_NOT_ACCEPTED_BY_AGENT`. Nothing is accepted or verified against the dataset owner by this workflow.

---

## 6. CLI workflow

```bash
python3 -m data_engineering.cli forgerynet-discover \
  --root "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --annotation-path /absolute/path/to/annotations.jsonl \
  --integrity-path /absolute/path/to/integrity.json \
  --access-evidence-path /absolute/path/to/access.json \
  --authorization-path /absolute/path/to/authorization.json \
  --dataset-version OWNER_VERSION_TOKEN \
  --output-dir /absolute/path/to/output \
  --force

python3 -m data_engineering.cli forgerynet-audit \
  --manifest /absolute/path/to/output/forgerynet_manifest.jsonl \
  --base-dir "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --root "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --integrity-path /absolute/path/to/integrity.json \
  --output-dir /absolute/path/to/audit \
  --force

python3 -m data_engineering.cli forgerynet-readiness \
  --manifest /absolute/path/to/output/forgerynet_manifest.jsonl \
  --base-dir "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --root "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --integrity-path /absolute/path/to/integrity.json \
  --split-dir /absolute/path/to/split_manifests \
  --experiment-config /absolute/path/to/visual_experiment_config.json \
  --output /absolute/path/to/readiness.json \
  --force
```

`forgerynet-discover` writes a candidate manifest only. `forgerynet-audit` and `forgerynet-readiness` are expected to exit `2` with `BLOCKED` while the registry entry is blocked. Invalid roots, missing annotations, mismatched checksums and invalid access evidence also exit `2`. No command modifies source media, accepts terms, creates a `TrainingAuthorization`, trains a model or writes a protected checkpoint.

---

## 7. Required status boundary

- Tooling: IMPLEMENTED AND TESTED.
- Discovery with no configured root: BLOCKED (`NOT_CONFIGURED`).
- Discovery with an absent root: BLOCKED (`NOT_PRESENT`).
- Any unresolved layout/checksum problem: BLOCKED (`PRESENT_INTEGRITY_BLOCKED`).
- Any unresolved governance problem: BLOCKED (`PRESENT_GOVERNANCE_BLOCKED`).
- Access pending or denied: BLOCKED.
- Real ForgeryNet research, training and evaluation: BLOCKED until independent evidence and scoped authorization exist.
