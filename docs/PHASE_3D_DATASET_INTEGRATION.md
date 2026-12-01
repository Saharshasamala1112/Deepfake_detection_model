# IndicDeepGuard Phase 3D — Dataset Integration Findings

**Date:** 2026-11-29  
**Branch:** `main...origin/main`  
**Overall status:** `BLOCKED` — no eligible local real-data dataset and no explicit scoped training approval were supplied.

This document records read-only discovery and eligibility findings. It does not create a dataset manifest, adapter, split, model, checkpoint or benchmark result. Only the permitted status labels are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Initial repository state

At the start of Phase 3D:

- branch: `main...origin/main`;
- HEAD: `132add745e3b43fb8fddd43e0551214b990c211e`;
- `git diff --check`: no output;
- Git porcelain entries: 46 (35 modified tracked entries, 11 untracked entries);
- all Phase 0–3C reports, `core/experiments/`, `core/training/`, `core/evaluation/`, `data_engineering/`, registry/manifests, model catalog, protected checkpoints and tests were inspected before any Phase 3D change;
- prior uncommitted work was preserved;
- no commit, push, merge, branch switch, dataset download, weight download, licence acceptance, external upload, sudo/system install or real-data training was performed.

Historical performance documents (`OPTIMIZATION_SUMMARY.md`, `PERFORMANCE_GUIDE.md`, `RELEASE_NOTES.md`, `VERIFICATION_CHECKLIST.md`) were read as historical context only. They are not authoritative evidence of a Phase 3D benchmark.

## 2. Inspection scope and constraints

The following were inspected read-only:

- the full repository tree, excluding `.git`, `frontend-react/node_modules` and `venv311`;
- immediate parent workspace directory names;
- repository symlinks;
- all existing manifests/annotation-like files;
- all local media files found by extension;
- the Phase 2 registry, governance implementation, manifest validator, splitting tools, adapters, protocols, audit and research-report code;
- the existing experiment root `experiments/visual/`.

No external dataset path was supplied by the user. No path outside the inspected local scope was opened. No dataset, licence, pretrained weight or private media was downloaded, accepted, uploaded or copied. No label, identity, consent, language or source-video value was inferred from a filename or folder name.

## 3. Dataset discovery result

| Finding | Evidence | Status |
|---|---|---|
| Real dataset identity | None supplied; `UNKNOWN` in the Phase 2.5 finding | `BLOCKED` |
| Real dataset version | None supplied; `UNKNOWN` | `BLOCKED` |
| Authoritative source | No dataset-specific source or owner statement supplied | `BLOCKED` |
| Real media files | 0 real images, videos or audio files found | `BLOCKED` |
| Real annotation files | 0 real JSON/JSONL/CSV/TSV annotation files found | `BLOCKED` |
| Structured local manifest | `examples/synthetic_manifest.jsonl` only; 12 software-fixture records | `BLOCKED` for research |
| Local fixture media | 12 flat-colour PNGs in `examples/synthetic_files/`, 205–206 bytes each | `BLOCKED` for research |
| Other images | `frontend-react/src/assets/hero.png` (UI asset) and one generated Grad-CAM JPEG in `outputs/` | Not dataset material |
| Symlinks to datasets | None found | `BLOCKED` |
| Protected train/val/test dataset layout | None found | `BLOCKED` |

`python3 -m data_engineering.cli validate --manifest examples/synthetic_manifest.jsonl --check-files` returned `status: valid` with 12 records. This validates software-fixture structure and hashes only; it does not make the fixture eligible research data.

The synthetic manifest declares `dataset_source=SYNTHETIC_TEST_FIXTURE`, `collection_source=GENERATED_LOCALLY_FOR_SOFTWARE_TESTS`, and fixture-only identity/source tokens. Its registry entry has `research_use.allowed: false`. It must never be used to claim detection performance, calibration, generalization or manipulation evidence.

## 4. Registry and governance evidence

`python3 -m data_engineering.cli registry` confirmed:

- `registry_version: 2.0`;
- 14 total entries;
- 13 external dataset entries with `status: BLOCKED` and `local_availability: NOT_PRESENT`;
- one local entry, `synthetic_test_fixture`, with `research_use_allowed: false`;
- no downloads, access requests, licence acceptances or private uploads performed;
- all registry `licence.accepted` flags remain false.

`python3 -m data_engineering.cli governance --manifest examples/synthetic_manifest.jsonl` returned `research_readiness_status: BLOCKED`, `schema_valid_records: 12`, `research_eligible: 0`, `technically_valid: 12` (when resolved with the manifest directory), and `rejected: 0`. The first listed blocker is that no sample is research-eligible because the fixtures are software tests and all external datasets remain blocked pending authorised local data.

No Phase 2 registry status was changed, no Phase 1 manifest schema was migrated, and no governance record was repaired. `SCHEMA_VERSION` remains `1.0`; registry/governance version remains `2.0`.

## 5. Missing eligibility evidence

A real-data Phase 3D run is `BLOCKED` until every item below is supplied by the dataset owner or authorised local curator.

| Required evidence | Current observation | Status |
|---|---|---|
| Dataset identity and version | No real identity/version supplied | `BLOCKED` |
| Authoritative source and owner | No dataset-specific source or owner statement supplied | `BLOCKED` |
| Licence/terms version and permitted use | No accepted terms recorded; all registry `licence.accepted` flags false | `BLOCKED` |
| Consent record where applicable | No consent documentation supplied | `BLOCKED` |
| Provenance and annotation source | No annotation provenance, acquisition date or sample/source mapping supplied | `BLOCKED` |
| Explicit `real`/`fake` labels | No real labels supplied; fixture labels are software metadata only | `BLOCKED` |
| Traceable manipulation categories | No real manipulation taxonomy or annotation mapping supplied | `BLOCKED` |
| Valid SHA-256 hashes for real files | No real hashes supplied or verified | `BLOCKED` |
| Identity/source-video grouping metadata | No opaque real identity, speaker or source-video groups supplied | `BLOCKED` |
| Duplicate/leakage checks | No real duplicate-hash check performed | `BLOCKED` |
| Group-disjoint train/val/test split | No split reference file or verified `ExperimentSplitSet` supplied | `BLOCKED` |
| Protected held-out test | No held-out assignment or access-control record supplied | `BLOCKED` |
| Governance report covering split samples | No real governance report supplied | `BLOCKED` |
| Scoped `TrainingAuthorization` | No explicit approval supplied | `BLOCKED` |

## 6. Read-only gate probe

A non-writing probe was constructed with `software_test=False`, a nonexistent split-reference path and no governance report, dataset gate evidence or authorization. The gate returned `BLOCKED` with 21 blockers:

```text
authorized_local_dataset must be True before real-data training
consent_documented must be True before real-data training
dataset terms must be explicitly accepted and recorded by the data owner
dataset_identity must be documented as a non-empty string
dataset_version must be documented as a non-empty string
duplicate_leakage_checks_pass must be True before real-data training
explicit_labels must be True before real-data training
explicit_training_approval is False in the experiment config
governance eligibility cannot be checked without a split reference
held_out_test_protected must be True before real-data training
identity_source_disjoint_splits must be True before real-data training
licence_verified must be True before real-data training
manipulation_labels_traceable must be True before real-data training
no governance report was supplied
no scoped TrainingAuthorization was supplied
no verified ExperimentSplitSet was supplied
permitted_use must be True before real-data training
provenance_documented must be True before real-data training
registry does not allow research use of this dataset
split reference file not found: examples/phase3d_split_reference.json
synthetic fixtures are software tests and cannot be research data
```

This probe created no output directory and trained nothing. It is evidence for stopping, not a partially passed gate.

## 7. Adapter and manifest changes

**Status: `NOT IMPLEMENTED`**

No dataset-specific adapter was added. No generic folder-name or file-content label guessing adapter was created. The existing `GenericFolderAdapter` remains unchanged and tested for explicitly annotated local layouts; all named external adapters remain `BLOCKED` interfaces in the Phase 2 registry.

No dataset-specific Phase 1 manifest was generated. No sample ID, hash, label, identity, manipulation type, source-video ID, language, dialect, licence or consent value was fabricated.

## 8. Manual onboarding required before any run

1. Supply an authorised local dataset with a stable identity/version and an authoritative source/owner record.
2. Have the data owner accept and record the exact licence/terms version and permitted-use scope. No acceptance was performed here.
3. Supply consent and provenance documentation, including annotation source and acquisition date, where applicable.
4. Provide explicit labels, manipulation categories and opaque identity/source-video grouping metadata.
5. Generate a Phase 1 schema `1.0` manifest with valid SHA-256 hashes and verified file paths.
6. Run the existing Phase 2 governance validation and confirm research-eligible samples.
7. Generate a protected, group-disjoint train/val/test split with the Phase 2 tooling and verify no duplicate-hash, identity, speaker or source-video leakage.
8. Produce a `DatasetGateReport` with every required field true and a governance report covering all split samples.
9. Issue an explicit scoped `TrainingAuthorization` with `approved=true`, a matching `approval_id`, named approver, ISO-8601 UTC timestamp and a scope naming the experiment and model.
10. Only then create a versioned `VisualExperimentConfig` and pass the existing gates.

Until all ten steps are completed and independently checked, Phase 3D dataset integration remains `BLOCKED`.

## 9. Status summary

| Activity | Status |
|---|---|
| Read-only discovery and audit | `IMPLEMENTED AND TESTED` |
| Eligibility verification | `BLOCKED` |
| Dataset-specific adapter | `NOT IMPLEMENTED` |
| Dataset-specific manifest | `NOT IMPLEMENTED` |
| Real leakage-safe split | `NOT IMPLEMENTED` |
| Scoped training authorization | `BLOCKED` |
| Real-data training | `BLOCKED` |
| Real-data held-out evaluation | `BLOCKED` |

## 10. Exact next action

Provide the authorised local dataset and the complete evidence package in section 5, then update the Phase 2 registry/governance records without changing their `2.0` contract. After the gate and authorization are explicitly supplied, run the existing Phase 3C protocol for EfficientNet-B0 and Xception under identical conditions. No benchmark may be run or reported before that point.

See `docs/PHASE_3C_EXPERIMENT_PROTOCOL.md` and `docs/PHASE_3D_IMPLEMENTATION_REPORT.md`.
