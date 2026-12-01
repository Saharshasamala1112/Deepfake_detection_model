# IndicDeepGuard Phase 2 — Implementation Report

**Date:** 2026-11-28  
**Branch:** `main...origin/main` (no commits, pushes, branch switches or remote changes made)

This report uses only the five permitted final status labels:
`IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`,
`BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Executive summary

| Area | Final status | Evidence |
|---|---|---|
| Phase 2 governance/acquisition/protocol tooling | `IMPLEMENTED AND TESTED` | 77 tests pass; compile check passes; CLI smoke checks produce structured JSON reports |
| Local repository and data inventory | `IMPLEMENTED AND TESTED` | Read-only filesystem inspection recorded in `docs/PHASE_2_DATA_INVENTORY.md` |
| Acquisition registry | `IMPLEMENTED AND TESTED` | 14 entries, 13 `BLOCKED`, 1 synthetic fixture `IMPLEMENTED AND TESTED`; registry validator rejects invalid statuses |
| Real dataset acquisition | `BLOCKED` | No authorised local copy, accepted terms, consent record or annotation provenance exists |
| Generic local folder adapter (Phase 1) | `IMPLEMENTED AND TESTED` | Existing adapter tests and CLI `discover` contract unchanged |
| Named external dataset adapters | `BLOCKED` | All remain availability stubs; no downloads or access requests performed |
| Governance classification | `IMPLEMENTED AND TESTED` | 12 synthetic records classified `technically_valid`, 0 `research_eligible` |
| Research split protocols | `IMPLEMENTED AND TESTED` | Group-disjoint in-domain split on synthetic fixtures: train 8 / val 2 / test 2, zero overlap warnings |
| Research evaluation on real data | `BLOCKED` | No real labelled held-out dataset |
| Training pipeline readiness | `PARTIALLY IMPLEMENTED` | Interfaces and loader smoke-tested; `train.py` manifest flags `IMPLEMENTED BUT NOT TESTED` |
| Audio / video-temporal / multimodal detection models | `NOT IMPLEMENTED` | Out of Phase 2 scope; no claim made |

**No research-grade accuracy, cross-dataset generalization, Telugu deepfake detection, audio deepfake detection or multimodal detection result is claimed.** Synthetic fixtures are software tests only.

---

## 2. Initial state before Phase 2

- Phase 0 image baseline (canonical `core/`, root compatibility shims) and Phase 1 dataset engineering were already present but uncommitted.
- `git status --short --branch` reported `main...origin/main` with many modified tracked files and untracked `core/`, `data_engineering/`, `docs/`, `examples/`, `tests/` and `backend/` directories.
- No Phase 2 files existed.
- No dataset download, user credential use, licence acceptance, training run or checkpoint change occurred during Phase 2.
- Verified environment: Python 3.13 with `cv2 5.0.0`, `numpy 2.2.4`, `torch 2.14.1+cpu`, `torchvision 0.29.1+cpu`, `fastapi 0.111.0`, `uvicorn 0.30.1`, `pytest 8.3.2`, `PIL 11.1.0`. No GPU, no new installs, no `sudo`.

---

## 3. Inventory

**Status: `IMPLEMENTED AND TESTED`** (read-only inventory).

- No `data/`, `datasets/` or named dataset directory exists.
- No video (`*.mp4`, `*.avi`, `*.mov`, `*.mkv`, `*.webm`) or audio (`*.wav`, `*.mp3`, `*.flac`, `*.aac`, `*.ogg`, `*.m4a`) file exists in the repository outside `frontend-react/node_modules`.
- Only local dataset-like material: 12 synthetic PNG files in `examples/synthetic_files/` (205–206 bytes each) and 12 schema-`1.0` records in `examples/synthetic_manifest.jsonl` (flat-colour generated test images).
- Other images are a UI asset (`frontend-react/src/assets/hero.png`) and a generated Grad-CAM artifact; neither is dataset material.
- Storage: `460G` total, `224G` available (`49%` used). Repository about `21M` excluding `.git` and `frontend-react/node_modules`; `frontend-react/node_modules` about `123M`.
- Full evidence: `docs/PHASE_2_DATA_INVENTORY.md`.

---

## 4. Dataset acquisition table

All external entries are `BLOCKED` in `data_engineering/dataset_registry.json`.

| Dataset | Modality | Verified source position | Licence field | Access field | Status |
|---|---|---|---|---|---|
| FaceForensics++ | image/video | Official GitHub README: access form; FaceForensics Terms of Use; code MIT | `VERIFIED_SOURCE_LINK`, not accepted | `REQUEST_REQUIRED` | `BLOCKED` |
| Celeb-DF v2 | video/image | Official GitHub README: Google/Tencent form; Terms to Use | `VERIFIED_SOURCE_LINK`, not accepted | `REQUEST_REQUIRED` | `BLOCKED` |
| DFDC | video | Meta dataset page found; licence text not retrieved | `UNVERIFIED` | `PLATFORM_OR_REQUEST_REQUIRED` | `BLOCKED` |
| DeeperForensics-1.0 | video/image | Official README: non-commercial research; Terms of Use PDF | `VERIFIED_SOURCE_LINK`, not accepted | `PUBLIC_DOWNLOAD_TERMS_REQUIRED` | `BLOCKED` |
| WildDeepfake | image/video | Secondary repository only; agreement form referenced | `UNVERIFIED` | `AGREEMENT_REQUIRED` | `BLOCKED` |
| ForgeryNet | image/video | Official README: non-commercial research/educational | `VERIFIED_SOURCE_LINK`, not accepted | `PUBLIC_DOWNLOAD_TERMS_REQUIRED` | `BLOCKED` |
| ASVspoof 2019 | audio | Official challenge page: registration, Edinburgh DataShare DOI | `REGISTERED_ACCESS_TERMS`, not accepted | `REGISTRATION_REQUIRED` | `BLOCKED` |
| ASVspoof 2021 | audio | Official page: ODC Attribution Licence, Zenodo subsets | `VERIFIED`, not accepted | `PUBLIC_DOWNLOAD` | `BLOCKED` |
| WaveFake | audio | Zenodo record: CC BY-SA 4.0, 28.9 GB | `VERIFIED`, not accepted | `PUBLIC_DOWNLOAD` | `BLOCKED` |
| FakeAVCeleb | multimodal | Official README: request form, data terms, code MIT | `VERIFIED_SOURCE_LINK`, not accepted | `REQUEST_REQUIRED` | `BLOCKED` |
| LAV-DF | multimodal | Official README: CC BY-NC 4.0, terms required | `VERIFIED`, not accepted | `TERMS_REQUIRED` | `BLOCKED` |
| Swecha Corpus | audio/video | Organisation site only; no corpus terms found | `UNVERIFIED` | `DATA_OWNER_APPROVAL_REQUIRED` | `BLOCKED` |
| Telugu speech resources | audio | No specific resource selected | `UNVERIFIED` | `SOURCE_SELECTION_REQUIRED` | `BLOCKED` |
| Synthetic test fixture | image | Locally generated | `TEST_FIXTURE_OWN_GENERATED` | `LOCAL` | `IMPLEMENTED AND TESTED` (software only; `research_use.allowed=false`) |

---

## 5. Implemented adapters

**Status: `IMPLEMENTED AND TESTED`** for the existing `GenericFolderAdapter`; **no new real-data adapter was implemented in Phase 2**.

- `GenericFolderAdapter` discovers local images/video, reads explicit annotation JSON/JSONL only, keeps unspecified values as sentinels and never infers labels, identity, language or consent from folder names.
- CLI `adapters` and `adapters --name generic_local_folder` report availability and required metadata.
- `discover` writes a candidate manifest only under an explicit `--root`; no network access.
- Tests `tests/test_adapters.py` cover folder discovery, explicit annotations, unsupported formats and unknown-adapter rejection.
- Phase 2 added no code that changes adapter behaviour or labels.

---

## 6. Blocked adapters

**Status: `BLOCKED`** for every named external dataset: `faceforensics++`, `celeb-df`, `dfdc`, `deeperforensics`, `wilddeepfake`, `forgerynet`, `asvspoof`, `wavefake`, `fakeavceleb`, `lav-df` and `swecha`.

Exact registry blockers include:

- no approved access, local copy or source-video/identity annotation;
- no verified licence text (DFDC, WildDeepfake);
- no registration or protocol files (ASVspoof 2019);
- no local audio, keys or metadata (ASVspoof 2021, WaveFake);
- no approved request form or paired audio/video metadata (FakeAVCeleb);
- no terms acceptance, annotations or paired data (LAV-DF);
- no authorised Swecha corpus, licence, consent record or annotation provenance; no contact was made.

No adapter stub was silently promoted to available. No download command exists.

---

## 7. Schema changes

**Status: `IMPLEMENTED AND TESTED`** (no manifest schema change).

- Phase 1 `SCHEMA_VERSION = "1.0"` is unchanged.
- Sentinels `UNKNOWN`, `UNAVAILABLE`, `NOT_APPLICABLE` are unchanged.
- No new manifest top-level fields were added; new registry/protocol outputs are separate JSON reports.
- Governance classifications (`research_eligible`, `licence_review`, `consent_review`, `rejected`, `technically_valid`) are report-only and are not written into manifests.
- `dataset_registry.json` introduces `registry_version = "2.0"` strictly for acquisition metadata, with `licence.accepted=false` everywhere.
- Tests `tests/test_manifest.py` and `tests/test_phase2.py` verify strict validation and registry status enforcement.

---

## 8. Governance

**Status: `IMPLEMENTED AND TESTED`** (policy implementation; real-data eligibility `BLOCKED`).

`data_engineering/governance.py` validates each record against:

- strict schema validation (invalid records become `rejected`; only field names are reported, never raw personal values);
- file existence and SHA-256 hash verification when files are checked;
- explicit dataset provenance (`dataset_source`, `original_source_id`, `collection_source`);
- registry status, licence verification and research-use permission;
- consent (`CONSENTED` or `NOT_APPLICABLE` accepted; `NOT_CONSENTED` rejected; other values require review);
- explicit identity/speaker/source group metadata;
- duplicate-hash indivisibility;
- Swecha safeguards.

Observed CLI result for `examples/synthetic_manifest.jsonl`:

```text
BLOCKED {'consent_review': 0, 'licence_review': 0, 'rejected': 0,
         'research_eligible': 0, 'technically_valid': 12} blockers 12
exit_code=2
```

This is the expected result: the fixtures are technically valid but their registry entry sets `research_use.allowed=false`.

---

## 9. Swecha safeguards

**Status: `IMPLEMENTED AND TESTED`** (synthetic tests); corpus integration `BLOCKED`.

- Authentic community recordings remain `real` with `manipulation_type=NOT_APPLICABLE`.
- `fake` requires `metadata.swecha_manipulation_label=ANNOTATED_FAKE`, explicit `manipulation_type`, provenance and `consent_status=CONSENTED`.
- Flags `synthetic_voice_clone`, `generated_from_community_identity` and `voice_conversion` block records.
- Raw names, contact details and secrets are rejected by schema validation and never copied into reports.
- No Swecha contact, download or upload was made.
- Policy is documented in `docs/SWECHA_DATA_GOVERNANCE.md`; synthetic tests verify propagation into governance.

---

## 10. Telugu readiness

**Status: `PARTIALLY IMPLEMENTED`** (protocol builder tested; real Telugu evaluation `BLOCKED`).

- Protocol filters `language="te"` only; other languages are excluded explicitly.
- `metrics` is always `null`; the builder does not compute or fabricate accuracy.
- No Telugu speech dataset was selected or licence-verified; no Telugu deepfake detection claim is made.
- Speaker/identity/source groups must be explicit and disjoint.
- Existing Phase 1 tests cover Telugu filtering, group overlap detection and null metrics; Phase 2 adds `telugu_holdout` scenario verification.

---

## 11. Split verification

**Status: `IMPLEMENTED AND TESTED`** on synthetic fixtures; real-data splits `BLOCKED`.

Scenarios implemented in `data_engineering/protocols.py`: `in_domain`, `cross_dataset`, `cross_manipulation`, `telugu_holdout`, `speaker_disjoint_audio`, `audio_video_pair_integrity`.

Observed CLI evidence with `examples/synthetic_manifest.jsonl`:

```text
in_domain:            COMPLETED, train 8 / val 2 / test 2, overlaps 0, metrics null (exit 0)
cross_dataset:        BLOCKED, single dataset_source (exit 2)
cross_manipulation:   BLOCKED, only one explicit fake manipulation_type (exit 2)
telugu_holdout:       BLOCKED, no records with language=te (exit 2)
speaker_disjoint_audio: BLOCKED, no audio records (exit 2)
audio_video_pair_integrity: BLOCKED, no explicit audio-video pairs (exit 2)
```

These blockers are correct behaviour for a single-source image-only fixture. Synthetic tests with modified fixtures verify successful cross-source holdout, explicit manipulation holdout, speaker-disjoint audio splitting, Telugu filtering and valid audio-video pairs.

---

## 12. Leakage verification

**Status: `IMPLEMENTED AND TESTED`** (detection logic); no real-data leakage audit possible (`BLOCKED`).

- Hard overlap fields: `identity_id`, `speaker_id`, `source_video_id`, `split_group`, `file_hash`.
- Duplicate SHA-256 hashes are indivisible via the Phase 1 splitter and rechecked in governance.
- Any hard overlap promotes a protocol to `BLOCKED`; warnings are not silently ignored.
- Every final split must contain both `real` and `fake`; `UNKNOWN` labels block splitting.
- Observed synthetic in-domain split: `overlaps 0`; cross-dataset test verified no source overlap between train/validation and test.
- Phase 1 tests `tests/test_splitting.py` cover identity, speaker and source-video leakage, duplicates and unknown labels.

---

## 13. Training readiness

**Status: `PARTIALLY IMPLEMENTED`**.

| Component | Status |
|---|---|
| `core/model.py`, `core/dataset.py`, `core/checkpoint.py` | `IMPLEMENTED AND TESTED` |
| `evaluate.py` manifest flags | `IMPLEMENTED AND TESTED` (Phase 1) |
| `train.py` manifest flags | `IMPLEMENTED BUT NOT TESTED` (flags present; no real training run) |
| Manifest loader smoke batch | `IMPLEMENTED AND TESTED` (synthetic fixture, no optimizer) |
| Real-data training | `BLOCKED` |
| Audio / video-temporal / multimodal models | `NOT IMPLEMENTED` |

Observed CLI evidence:

```text
phase_2_training_run NOT IMPLEMENTED
real_dataset_training BLOCKED
manifest_loader_inputs COMPLETED
blockers 12
exit_code=2
```

No optimizer step, training epoch, threshold change or checkpoint write was performed. Details: `docs/PHASE_2_TRAINING_READINESS.md`.

---

## 14. Tests

**Status: `IMPLEMENTED AND TESTED`**.

Exact final command and result:

```bash
python3 -m pytest -q
# 77 passed, 2 warnings in 5.90s
```

The two warnings are third-party Starlette/anyio deprecation warnings, not test failures.

Coverage includes registry validation and error handling, adapter detection, annotation parsing, hashing, duplicates, licence/consent/provenance validation, Swecha safeguards, Telugu filtering, identity/speaker/source splits, cross-dataset split validation, audio-video pair integrity (including no-pairs blocking), manifest loading, training readiness, checkpoint immutability, reproducibility and consolidated-report claim boundaries.

All fixtures are synthetic and local. No test downloads data, trains a model or writes to repository checkpoints.

---

## 15. Files

Created in Phase 2:

- `data_engineering/dataset_registry.json`
- `data_engineering/registry.py`
- `data_engineering/governance.py`
- `data_engineering/protocols.py`
- `data_engineering/readiness.py`
- `data_engineering/research_report.py`
- `tests/test_phase2.py`
- `docs/PHASE_2_DATA_INVENTORY.md`
- `docs/DATASET_ACQUISITION_GUIDE.md`
- `docs/SWECHA_DATA_GOVERNANCE.md`
- `docs/RESEARCH_EVALUATION_PROTOCOL.md`
- `docs/PHASE_2_TRAINING_READINESS.md`
- `docs/PHASE_2_IMPLEMENTATION_REPORT.md`

Modified in Phase 2:

- `data_engineering/__init__.py` — public exports for new modules
- `data_engineering/cli.py` — `registry`, `governance`, `protocol`, `research-report`, `training-readiness` commands and explicit error handling
- `README.md` — honest Phase 2 status, links and commands

No Phase 0 model/checkpoint file or Phase 1 manifest/adapter/split/audit implementation was modified in Phase 2.

---

## 16. Exact commands and observed results

All commands were run from the repository root.

```bash
python3 -m compileall -q data_engineering core tests train.py evaluate.py
# COMPILE_OK

python3 -m pytest -q
# 77 passed, 2 warnings

python3 -m data_engineering.cli registry
# registry_version 2.0; entries 14; BLOCKED 13

python3 -m data_engineering.cli registry --dataset swecha-corpus
# BLOCKED UNVERIFIED DATA_OWNER_APPROVAL_REQUIRED False

python3 -m data_engineering.cli governance \
  --manifest examples/synthetic_manifest.jsonl \
  --json-report /tmp/opencode/phase2_governance_final.json --force
# BLOCKED; technically_valid 12; research_eligible 0; exit_code=2

python3 -m data_engineering.cli protocol \
  --manifest examples/synthetic_manifest.jsonl \
  --scenario in_domain --output /tmp/opencode/phase2_in_domain.json --force
# COMPLETED; train 8 val 2 test 2; overlaps 0; metrics null; exit_code=0

python3 -m data_engineering.cli protocol \
  --manifest examples/synthetic_manifest.jsonl \
  --scenario cross_dataset --output /tmp/opencode/phase2_cross_dataset_final.json --force
# BLOCKED; requires at least two explicit dataset_source values; exit_code=2

python3 -m data_engineering.cli research-report \
  --manifest examples/synthetic_manifest.jsonl \
  --output /tmp/opencode/phase2_research_report_final.json --force
# BLOCKED; research_claims_allowed False; registry BLOCKED 13 / IMPLEMENTED AND TESTED 1;
# in_domain COMPLETED, all other scenarios BLOCKED; 18 blockers; exit_code=2

python3 -m data_engineering.cli training-readiness \
  --manifest examples/synthetic_manifest.jsonl \
  --output /tmp/opencode/phase2_training_readiness_final.json --force
# NOT IMPLEMENTED training run; BLOCKED real training; loader COMPLETED; exit_code=2

git diff --exit-code -- best_model.pth training/model.pth
# CHECKPOINTS_UNCHANGED

git diff --check
# DIFF_CHECK_OK
```

Note: synthetic manifest `file_path` values are relative to `examples/`; omit `--base-dir` for these fixtures (the manifest directory is the default). For real data, pass the actual dataset root explicitly.

---

## 17. Manual access actions required from the user

1. Read the current official terms for each candidate dataset in `docs/DATASET_ACQUISITION_GUIDE.md`.
2. Complete forms, registration or terms acceptance personally where required (FaceForensics++, Celeb-DF, DFDC, DeeperForensics, WildDeepfake, ForgeryNet, ASVspoof 2019, FakeAVCeleb, LAV-DF).
3. Download from official sources locally only; never place credentials in the repository.
4. Preserve official labels, source/speaker/identity IDs, manipulation types and split assignments; do not infer them.
5. For Swecha, obtain explicit owner authorisation and written licence, consent scope and permitted use; keep community data local and never upload it externally.
6. Select and licence-verify a concrete Telugu speech resource before any language-specific work.
7. Build candidate manifests with `discover`, run `governance` and `research-report`, and only then update registry `local_availability`, `licence.accepted` and `blocking_reason` with evidence.

No automated tool performed any of these actions.

---

## 18. Blockers

| Blocker | Status | Exact reason |
|---|---|---|
| Real dataset acquisition | `BLOCKED` | No authorised local copy exists for any named dataset |
| Licence acceptance | `BLOCKED` | No terms were accepted on the user's behalf; `licence.accepted=false` for all entries |
| DFDC licence | `BLOCKED` | Official licence text was not verified from fetched pages |
| WildDeepfake provenance | `BLOCKED` | Only a secondary repository was found; authoritative licence/source incomplete |
| Swecha corpus | `BLOCKED` | No owner authorisation, licence, consent record or annotation provenance; no contact made |
| Telugu resources | `BLOCKED` | No specific licence-verified resource selected |
| Research eligibility | `BLOCKED` | 0 research-eligible samples; synthetic fixtures are software tests |
| Cross-dataset / cross-manipulation / speaker / Telugu / pair protocols on current fixture | `BLOCKED` | Fixture has one source, one manipulation type, no audio, no `language=te`, no audio-video pairs |
| Real training | `BLOCKED` | No labelled held-out real data; training prohibited in Phase 2 |
| Audio/video/multimodal detection | `NOT IMPLEMENTED` | Out of Phase 2 scope; no model exists |

---

## 19. Phase 3 recommendation

**Recommendation: `BLOCKED` until the gates below are satisfied.**

1. User manually acquires at least one authorised real dataset and records exact terms/licence identifiers.
2. Registry entry changes from `BLOCKED` to a truthful final status with real local paths.
3. Manifest records contain explicit provenance, labels, manipulation types, identity/speaker/source groups and consent scope.
4. `governance` reports research-eligible samples with no unresolved blockers for the evaluated subset.
5. `research-report` has no hard leakage overlaps, both classes in every split and a scenario matching the intended claim.
6. A **separately approved** training/evaluation run uses a new checkpoint path; `best_model.pth` and `training/model.pth` remain untouched.
7. Only then may metrics be reported, scoped strictly to the evaluated dataset and split. No claim may exceed the evidence.

Audio, video-temporal, multimodal and Telugu model work should remain `NOT IMPLEMENTED`/`BLOCKED` until distinct data and architecture work is explicitly approved.

---

## 20. Git and checkpoint integrity

- Branch remained `main...origin/main`; no commit, push, branch switch or remote change was made.
- Many Phase 0/1 changes and all new Phase 2 files remain uncommitted; this was intentional.
- `git diff --exit-code -- best_model.pth training/model.pth` succeeded.
- `git diff --check` succeeded.
- Checkpoint SHA-256 values observed before and after Phase 2:
  - `best_model.pth`: `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` (16,334,009 bytes)
  - `training/model.pth`: `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` (36,617 bytes)
- `training/model.pth` remains incompatible with the canonical architecture and was not unsafely loaded.
