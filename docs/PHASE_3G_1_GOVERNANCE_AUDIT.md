# Phase 3G.1 — Governance, Integrity and Gate Audit

**Verification date:** 2026-11-29  
**Outcome:** readiness tooling enabled; real-data onboarding and training remain `BLOCKED`.

This audit records what the Phase 3G.1 tooling checks and what it refuses to assume. It is not a permission record and not a research result.

---

## 1. Local discovery

| Check | Result |
|---|---|
| `INDICDEEPGUARD_FACEFORENSICS_ROOT` | unset |
| Configured repository data directories | `MISSING` |
| Registry `local_availability.paths` | empty |
| Eligible local real dataset | `NOT PRESENT` |
| JSONL manifests in scope | only `examples/synthetic_manifest.jsonl` |
| Synthetic manifest `research_use.allowed` | `false` |

Discovery examines only: an explicit `--root`, `INDICDEEPGUARD_FACEFORENSICS_ROOT`, and paths already recorded in the registry. No broad filesystem search was run. No synthetic file was counted as FaceForensics++ data.

---

## 2. Contracts preserved

| Contract | Evidence |
|---|---|
| Manifest schema | `1.0` in `data_engineering/manifest.py`, unchanged. The adapter emits only `validate_record`-accepted records. |
| Adapter imports | `data_engineering.adapters` still exports `ADAPTER_REGISTRY`, `get_adapter`, `list_adapters`, `DatasetAdapter`, `AdapterResult`, `StubDatasetAdapter` and `AdapterSpec`. |
| Registry/governance | Existing `2.0` registry and `validate_governance` rules are reused; no parallel registry, schema or governance policy was introduced. |
| Splitting | Existing `split_manifest`, `detect_split_overlaps`, `find_duplicate_hashes` and `write_split_manifest` are reused. |
| Dataset gate | Existing `core.training.gate.check_dataset_gate` is called with explicit evidence; no gate was weakened. |
| Experiment gate | Existing `core.experiments.gate.check_experiment_gate` remains the only real-data experiment gate. |
| Classifier catalog | `efficientnet_b0_v1` and `xception_v1` remain version `1.0.0`, one-logit, higher-means-`FAKE`. |
| Checkpoint safety | Protected Phase 0 checkpoints remain non-writable destinations. |

Converting `data_engineering/adapters.py` into `data_engineering/adapters/` preserved the public import surface. The new dataset-specific module is at `data_engineering/adapters/faceforensics.py`.

---

## 3. Annotation and provenance audit

The adapter requires an explicit annotation entry for every recognized media file. It rejects a sample when any of these is absent:

`label`, `manipulation_type`, `identity_id`, `original_source_id`, `source_video_id`, `split_group`, `license`, `consent_status`, `collection_source`, `dataset_version`, `annotation_provenance`, `target_sequence_id`.

Explicit `NOT_APPLICABLE` is accepted only where the manifest schema permits it (`manipulation_type` for real samples and `consent_status` where the owner records no consent requirement). Every other required value must be a non-sentinel opaque token or permitted explicit value.

The audit checks:

| Area | Behavior |
|---|---|
| Sample IDs | Strict opaque-token validation; duplicate sample IDs rejected. |
| Labels | `real` / `fake` only; cross-checked against the official folder role. |
| Manipulation categories | Recognized methods only; real requires `NOT_APPLICABLE`; fake cannot be `NOT_APPLICABLE`. |
| Source relationships | Parsed target/source sequence metadata must match the explicit annotation. |
| Identity / source grouping | `identity_id`, `source_video_id` and `split_group` are preserved; never inferred from filenames. |
| Provenance | `dataset_source`, `original_source_id`, `collection_source` and `annotation_provenance` must be explicit. |
| Version | One opaque dataset version is required; conflicting versions reject samples. |
| File integrity | SHA-256 recomputed from each local file; missing or unreadable files are failures. |
| File format | Only recognized image/video extensions and the explicitly selected modality are mapped; frame preparation checks FPS, frame count, derived duration and decoded dimensions. |
| Licence and consent | Values are recorded only from owner evidence; missing values remain missing and block governance. |
| Authorization evidence | Owner-supplied JSON is summarized but never treated as agent acceptance or verified permission. |

Missing fields are reported in `AdapterResult.missing_metadata` and `errors`; they are never filled with plausible guesses.

---

## 4. Integrity, duplication and split leakage

`build_inventory` reports counts by label, manipulation, identity, source video, compression and version. It records:

- missing files;
- SHA-256 mismatches;
- label/manipulation contradictions;
- provenance and annotation-provenance gaps;
- duplicate SHA-256 groups;
- original/manipulated relationship groups;
- split overlap warnings.

`ff-split` calls `split_manifest` with `allow_unknown_groups=False`. Therefore a protected split is not created when opaque grouping metadata is absent. Splitting unions samples by group and duplicate hash before assignment, then checks overlap on `identity_id`, `speaker_id`, `source_video_id`, `split_group` and `file_hash`. Fixed seeds and sorted stable hashes make the assignment reproducible.

Synthetic fixture verification confirmed:

- all splits non-empty;
- no group appears in more than one split;
- each source-video group kept its original and manipulated derivative together;
- duplicate hashes and a deliberately untraceable `label_source` were reported as integrity blockers.

---

## 5. Dataset gate evidence

The 12 required `check_dataset_gate` conditions remain:

1. `authorized_local_dataset`
2. `dataset_identity`
3. `dataset_version`
4. `licence_verified`
5. `permitted_use`
6. `consent_documented`
7. `provenance_documented`
8. `explicit_labels`
9. `manipulation_labels_traceable`
10. `identity_source_disjoint_splits`
11. `duplicate_leakage_checks_pass`
12. `held_out_test_protected`

`build_training_readiness` derives each value only from supplied artifacts. It never supplies a `TrainingAuthorization` and never starts training. With the current checkout, the gate is `BLOCKED` because no authorized local dataset, verified terms acceptance, registered local copy, governance eligibility or protected split exists.

The experiment gate was probed with a non-writing synthetic configuration and no authorization. It returned `BLOCKED`, including these exact blockers:

- `no scoped TrainingAuthorization was supplied`
- `no verified ExperimentSplitSet was supplied`
- `no governance report was supplied`
- `explicit_training_approval is False in the experiment config`
- `dataset terms must be explicitly accepted and recorded by the data owner`

Synthetic fixtures are explicitly refused as research evidence.

---

## 6. Protected artifacts

Protected checkpoint hashes were preserved during Phase 3G.1:

| Artifact | SHA-256 |
|---|---|
| `best_model.pth` | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` |
| `training/model.pth` | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` |

`assert_writable_checkpoint_path` continues to raise `PermissionError` for both paths. No experiment checkpoint was written.

---

## 7. Governance decision

| Decision | Status | Reason |
|---|---|---|
| Discover real FaceForensics++ data | `BLOCKED` | No authorized local root supplied. |
| Map annotated local files to manifest `1.0` | `IMPLEMENTED AND TESTED` | Synthetic-only fixture coverage; real files absent. |
| Accept terms or claim permission | `NOT IMPLEMENTED` | Explicitly outside agent authority. |
| Extract bounded frames | `IMPLEMENTED AND TESTED` | Synthetic-only fixture coverage; originals unchanged. |
| Create protected group-disjoint split | `IMPLEMENTED AND TESTED` | Synthetic-only fixture coverage; metadata missing blocks real runs. |
| Train or evaluate on FaceForensics++ | `BLOCKED` | No accepted terms, provenance, protected split or scoped authorization. |
| Modify protected checkpoints | `NOT IMPLEMENTED` | Deliberately refused by checkpoint safety checks. |

No governance rule was relaxed to make the dataset appear eligible.
