# IndicDeepGuard Phase 3C — Experiment Protocol

**Date:** 2026-11-29  
**Status:** `IMPLEMENTED AND TESTED` for protocol infrastructure; real-data experiments `BLOCKED`.

This document defines how a visual experiment may be run. It is not a benchmark result. Only the permitted status labels are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Preconditions

Before any code change, the complete Phase 0–3B repository state was inspected: all phase reports, the visual model catalog, EfficientNet and Xception implementations, preprocessing, safe checkpoint loading, Phase 3B training/evaluation infrastructure, Phase 2 registry/manifests/governance/splitting tools, and the full test suite. Git status and protected checkpoint hashes were recorded. All prior changes were preserved; no commit, push, branch switch, download, licence acceptance or real training was performed.

## 2. Dataset eligibility gate

A real-data experiment is `BLOCKED` unless **all** of the following are supplied and verified:

1. Explicit dataset identity and version under a local path.
2. Authoritative source and a versioned JSONL manifest with explicit `real`/`fake` labels and declared manipulation categories.
3. Dataset-specific licence/terms, accepted by the data owner outside this workflow, plus provenance and consent records where applicable.
4. Valid SHA-256 file hashes and explicit opaque identity/source-video metadata.
5. A Phase 2 generated, group-disjoint train/validation/test split with a protected held-out test set.
6. A Phase 2 governance report classifying every split sample as `research_eligible`.
7. Complete Phase 3B dataset gate evidence.
8. A signed, scoped `TrainingAuthorization` whose `approval_id` matches the experiment config and whose scope covers the experiment.

`core.experiments.check_experiment_gate` reads these artifacts; it never accepts a licence, infers a label, repairs a manifest or downloads anything. Synthetic fixtures, including the 12 flat-colour PNGs in `examples/`, are rejected as research data. The gate's `required_information` field lists the exact missing inputs.

**Current result:** no eligible dataset exists in this checkout; 13 registry entries are `BLOCKED` and 1 synthetic fixture entry is explicitly non-research. Real-data experimentation remains `BLOCKED`.

## 3. Versioned configuration

`VisualExperimentConfig` (schema `1.0`) declares:

- `experiment_id`, `model_id`, `model_version` validated against `VISUAL_MODEL_SPECS`;
- `dataset_id`, `dataset_version`, explicit manifest and split reference paths;
- `group_policy`, `split_id`, fixed `seed`;
- the single declared preprocessing profile (`128×128`, ImageNet mean/std);
- frozen evaluation threshold and `test_access_policy = frozen_after_validation_checkpoint_selection`;
- `software_test` flag and a validated `training` override mapping.

Unknown keys, unknown or non-classifier model IDs, mismatched versions, invalid seeds/thresholds and paths containing traversal characters are rejected. `training_config()` resolves all checkpoint/history/summary paths **inside** the new experiment directory and defaults `explicit_training_approval` to `False`.

## 4. Split reference and leakage checks

`ExperimentSplitSet` is a frozen reference to an externally generated split. It enforces:

- non-empty, unique, opaque sample IDs in each split;
- no sample ID overlap between train, validation and test;
- explicit non-sentinel group tokens covering every split sample;
- no group token shared across splits;
- consistency of `split_id`, `group_policy` and seed with the experiment config.

`check_manifest_supports_splits` additionally verifies explicit `real`/`fake` labels, valid SHA-256 hashes and no duplicate file hash crossing split boundaries. These checks never create a split.

## 5. Execution sequence

1. Refuse to run when the gate is `BLOCKED`, when the experiment directory already exists, or when the gate status does not match `software_test`. **No artifact is written and the held-out test dataset is never touched.**
2. Create a new `experiments/visual/<experiment_id>/` directory.
3. Write `config.json`, `gate_report.json`, `split_reference.json`, `dataset_reference.json` and `training_config.json`.
4. Train with `VisualTrainer` using only train and validation loaders; the checkpoint is selected by the configured validation metric only.
5. Append `training_history.jsonl` and write `training_summary.json` and `training_outcome.json`.
6. Reload the selected checkpoint into a fresh model with `weights_only=True` strict loading; write `checkpoint_metadata.json` with its SHA-256.
7. Evaluate validation once, then evaluate the protected test split exactly once with the frozen threshold; write `evaluation_val.json`, `evaluation_test.json` and `error_analysis.json`.
8. Write `result.json` with status, checkpoint hash, test-access count, duration and claim boundary.

The runner refuses a second test evaluation at runtime. No test metric is used to choose a threshold, checkpoint, epoch or model.

## 6. Integrity and isolation

- Protected Phase 0 artifacts `best_model.pth` and `training/model.pth` are never writable destinations.
- New checkpoints and reports refuse to overwrite existing files.
- Checkpoint metadata records model identity/version, architecture, epoch, selection metric, seed, split ID and SHA-256.
- Manifest SHA-256 is recorded when a real local manifest is supplied; software tests declare in-memory records instead.
- All paths in reports are local; no raw personal data or external upload is involved.

## 7. Software tests

Synthetic tensors and in-memory records are used only in `tests/test_phase3c.py`, explicitly marked `software_test=True`, confined to pytest temporary directories and reported as `COMPLETED_SOFTWARE_TEST`. They validate configuration, gate blockers, split discipline, checkpoint isolation, reproducibility, model selection, evaluation generation and descriptor analysis. They are never research evidence.

## 8. Exact action required to unblock

Supply an authorised local dataset with the eight items in section 2, register it in `data_engineering/dataset_registry.json` with caller-verified licence acceptance, generate group-disjoint splits with the Phase 2 tooling, produce the governance report, and issue a scoped signed `TrainingAuthorization`. Only then may a real EfficientNet-B0 and Xception run be executed under this protocol and independently reviewed.
