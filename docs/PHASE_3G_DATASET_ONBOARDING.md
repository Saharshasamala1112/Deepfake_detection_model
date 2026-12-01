# Phase 3G — Dataset Discovery and Onboarding Readiness

**Phase:** Phase 3G — authorized real-data integration and research validation.  
**Date:** 2026-11-29.  
**Overall status:** `BLOCKED` — no eligible real dataset was found in the inspected local scope.  
**Onboarding tooling status:** `IMPLEMENTED AND TESTED` — existing Phase 1/2 CLI tools were reused; no competing registry, manifest format or adapter was created.  

This document uses only the permitted engineering status labels: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`. It records discovery and readiness only. It does not authorize training, accept a licence, infer consent, infer labels, or claim research results.

---

## 1. Scope and audit boundary

Before any Phase 3G file was written, the following were read or inspected:

- all implementation reports for Phases 0–3F, including `README.md` and the phase implementation reports in `docs/`;
- `data_engineering/` source, `data_engineering/dataset_registry.json`, manifest validation, governance, adapters, audit, split generation, protocols, readiness and research-report code;
- `core/training/`, `core/experiments/`, `core/models/`, `core/evaluation/`, `core/forensics/` and the Phase 3F API/frontend integration;
- `tests/`, `pytest.ini`, `examples/`, `experiments/visual/` and all current Markdown documentation;
- Git branch, HEAD, tracking state and working-tree status.

No dataset, licence, terms, pretrained weight or private media was downloaded, accepted, scraped, uploaded or copied. No dataset owner, Swecha or external party was contacted. No path outside the repository and its immediate parent workspace name list was opened. No original dataset file was modified.

---

## 2. Read-only discovery scope

The following local sources were inspected:

| Source | Result |
|---|---|
| Repository tree excluding `.git`, `frontend-react/node_modules`, `venv311` and build output | No real dataset directory found |
| Immediate parent workspace `/home/saharsha/ip-2` | Only `Deepfake_detection_model` exists |
| Repository symlinks | No dataset symlinks found |
| Existing manifests and annotation-like files | `examples/synthetic_manifest.jsonl` only; software fixture, not research data |
| Local media by image/video/audio extension | 12 flat-colour synthetic PNGs, one UI asset and generated inference/Grad-CAM artifacts; no real dataset media |
| Existing registry entries | 14 entries: one local synthetic fixture and 13 external candidates; all external entries `NOT_PRESENT` and `BLOCKED` |
| Previously configured local dataset paths | Only `examples/synthetic_files` and `examples/synthetic_manifest.jsonl` are marked `PRESENT`; all external `paths` arrays are empty |
| `experiments/visual/` | Only `README.md`; no experiment run directory or checkpoint |

The previously documented `/home/saharsha/.config/swecha` and `/home/saharsha/viswam/swecha-cli` paths are tool/configuration locations, not dataset copies, and were not treated as dataset material.

---

## 3. Candidate dataset inventory

The source claims below are limited to the evidence already recorded in `data_engineering/dataset_registry.json` (registry verification date 2026-11-28). They were not re-fetched or expanded during Phase 3G. `UNKNOWN` means the registry does not record the value; it is not an inferred value.

### 3.1 Identity, availability, authorization and governance

| Candidate | Registry id / version | Local availability | Authoritative source / owner | Licence and permitted use | Access restrictions | Governance status |
|---|---|---|---|---|---|---|
| FaceForensics++ | `faceforensics++`; release version `UNKNOWN` | `NOT_PRESENT`; `paths=[]` | Official repository `https://github.com/ondyari/FaceForensics`; no separate owner/provider field is recorded | FaceForensics Terms of Use for data, MIT for code; `licence.accepted=false`; conditional research use recorded | `REQUEST_REQUIRED`; credentials required; user must submit the official form and download locally | `BLOCKED` |
| Celeb-DF v2 | `celeb-df-v2`; version `v2` from the recorded release identity | `NOT_PRESENT`; `paths=[]` | Official repository `https://github.com/danmohaha/celeb-deepfakeforensics`; no separate owner/provider field is recorded | Terms to Use Celeb-DF via the official form; `licence.accepted=false`; conditional research use recorded | `REQUEST_REQUIRED`; credentials required; user must obtain the download link and preserve source-video metadata | `BLOCKED` |
| Deepfake Detection Challenge (DFDC) | `dfdc`; release version `UNKNOWN` | `NOT_PRESENT`; `paths=[]` | Meta AI dataset page recorded; DFDC project site was not retrievable during Phase 2 source verification | `UNVERIFIED`; `licence.accepted=false`; research use conditional on verifying and accepting actual terms | `PLATFORM_OR_REQUEST_REQUIRED`; credentials required; user must complete any registration or acceptance personally | `BLOCKED` |
| DeeperForensics-1.0 | `deeperforensics-1.0`; version `1.0` | `NOT_PRESENT`; `paths=[]` | Official repository `https://github.com/EndlessSora/DeeperForensics-1.0`; no separate owner/provider field is recorded | Non-commercial research under dataset Terms of Use, MIT code; `licence.accepted=false`; conditional research use recorded | `PUBLIC_DOWNLOAD_TERMS_REQUIRED`; user must review and personally accept the Terms of Use | `BLOCKED` |
| ForgeryNet | `forgerynet`; release version `UNKNOWN` | `NOT_PRESENT`; `paths=[]` | Official repository `https://github.com/yinanhe/ForgeryNet`; no separate owner/provider field is recorded | Restricted to non-commercial research/educational purposes; `licence.accepted=false`; conditional research use recorded | `PUBLIC_DOWNLOAD_TERMS_REQUIRED`; user must confirm eligibility and preserve official annotations | `BLOCKED` |
| WildDeepfake | `wilddeepfake`; release version `UNKNOWN` | `NOT_PRESENT`; `paths=[]` | Only a secondary repository README is recorded: `https://github.com/opentai/wild-deepfake`; authoritative source not verified | `UNVERIFIED`; `licence.accepted=false`; conditional research use recorded | `AGREEMENT_REQUIRED`; credentials required; privacy-protection controls referenced but not verified | `BLOCKED` |
| Synthetic software-test fixtures | `synthetic_test_fixture`; version `UNKNOWN` | `PRESENT`: `examples/synthetic_files`, `examples/synthetic_manifest.jsonl` | Generated locally for software tests; no external authoritative source | `TEST_FIXTURE_OWN_GENERATED`; `research_use.allowed=false` | `LOCAL`; no access restriction | `IMPLEMENTED AND TESTED`, but not research-eligible |

### 3.2 Annotations, metadata, splits and provenance

| Candidate | Annotation availability | Label definitions | Manipulation categories | Identity / source-video metadata | Existing train/val/test splits | Consent and provenance documentation | Exact missing information |
|---|---|---|---|---|---|---|---|
| FaceForensics++ | Official annotation files not present locally; registry requires `identity_id`, `original_source_id`, `manipulation_type`, `license`, `source_video_id` | Not verified locally; explicit `real`/`fake` labels must be supplied by authoritative metadata | Not enumerated locally; registry declares suitability for cross-manipulation protocols but no local category list | Required, absent locally | None present; registry lists possible protocol roles only | Source link and terms link recorded; no consent record and no annotation provenance | Approved access, local copy, authoritative annotations, explicit label definitions, manipulation list, identity/source IDs, licence acceptance, consent/provenance record, protected split |
| Celeb-DF v2 | No local annotations; official folder categories are described in registry source claims but no files are present | Not verified locally; explicit labels required | Not enumerated locally; synthesis source must not be guessed from folder names | Required, absent locally | None present | Terms link recorded; no consent record or annotation provenance | Approved access, local copy, authoritative annotations, identity/source IDs, licence acceptance, consent/provenance record, protected split |
| DFDC | No local `metadata.json`, `train.csv` or annotation files; registry records that official metadata would be required | Not verified locally; explicit labels required | Not enumerated locally; must come from authoritative metadata | `original_source_id` required and recommended group policy is `source_video`; absent locally | None present | No verified licence text; no consent or annotation provenance | Verified authoritative licence text, personal acceptance, local copy, official annotations, source-video IDs, consent/provenance record, protected split |
| DeeperForensics-1.0 | No local annotations; registry requires identity, source, manipulation and licence metadata | Not verified locally; explicit labels required | Not enumerated locally | Required, absent locally | None present | Terms link recorded; no consent record or annotation provenance | Personal Terms of Use acceptance, local copy, official annotations, identity/source IDs, consent/provenance record, protected split |
| ForgeryNet | No local annotation files; registry records that official unified image/video annotations exist upstream | Not verified locally; explicit labels required | Registry says multiple forgery methods are annotated upstream; no local category list | `original_source_id` and `split_group` required; absent locally | None present | Source licence link recorded; no consent record or annotation provenance | Local copy, official annotation files, explicit manipulation categories, source IDs, licence acceptance, consent/provenance record, protected split |
| WildDeepfake | No local annotations; source claim references an agreement form and privacy controls | Not verified locally; explicit labels required | Not enumerated locally; must not be inferred from filenames | `dataset_source` and `original_source_id` required; absent locally | None present | Authoritative source, licence text and agreement not verified; no consent record | Authoritative source/owner, licence text, personal agreement, local copy, official annotations, source IDs, privacy/consent evidence, protected split |
| Synthetic fixtures | 12 records with explicit software-test metadata | `real`/`fake` labels are fixture annotations for software tests only | `NOT_APPLICABLE` for real fixtures; no manipulation categories | Opaque synthetic identity/source tokens only | Tooling-only split reports may be generated in temporary directories | `NOT_APPLICABLE`; fixture note states they are not research data | Not eligible for research under any circumstances; `research_use.allowed=false` |

No real image, video or audio sample was found. No real annotation file was found. No licence was accepted. No label, manipulation type, identity, speaker, language, dialect, consent value or source-video ID was inferred from a file or folder name.

---

## 4. Eligibility decision

**No eligible real dataset exists in this checkout. Status: `BLOCKED`.**

The decision follows the existing governance rules:

1. A candidate must have a local copy registered in `data_engineering/dataset_registry.json`.
2. Its licence must have verified status and recorded acceptance by the data owner.
3. Its permitted research use must be explicit.
4. Consent/provenance evidence and annotation provenance must be present.
5. Labels and manipulation categories must be explicit.
6. Every sample must have a valid SHA-256 hash and opaque identity/source-video grouping metadata.
7. A governance report must classify every split sample as `research_eligible`.
8. A group-disjoint protected split and scoped `TrainingAuthorization` must exist.

None of the six external candidates satisfies these prerequisites locally. The synthetic fixture satisfies software tooling checks but is explicitly excluded from research use.

---

## 5. Onboarding procedure for a future eligible dataset

This procedure is `IMPLEMENTED AND TESTED` as tooling; it has not been executed on real data because none is available.

1. Supply the local dataset root and stable dataset identity/version. Update the existing registry entry only after the data owner has personally accepted the exact terms and recorded permitted use.
2. Supply authoritative annotations. Do not infer labels from directory names unless the existing `GenericFolderAdapter` is explicitly selected and its `metadata.label_source="explicit_folder_name"` contract is accepted by the data owner. That contract is a software onboarding mechanism, not permission to use the data.
3. Run discovery into a new temporary manifest:

   ```bash
   python3 -m data_engineering.cli discover \
     --adapter generic_local_folder \
     --root /path/to/authorised/dataset \
     --dataset-source REGISTERED_DATASET_ID \
     --modality image \
     --annotation-path /path/to/authoritative_annotations.jsonl \
     --output-manifest /tmp/opencode/phase3g_manifest.jsonl --force
   ```

4. Validate hashes, schema and files:

   ```bash
   python3 -m data_engineering.cli validate \
     --manifest /tmp/opencode/phase3g_manifest.jsonl --check-files
   ```

5. Run governance and confirm at least one `research_eligible` sample:

   ```bash
   python3 -m data_engineering.cli governance \
     --manifest /tmp/opencode/phase3g_manifest.jsonl \
     --base-dir /path/to/authorised/dataset \
     --json-report /tmp/opencode/phase3g_governance.json --force
   ```

6. Generate group-aware train/validation/test splits with an explicit seed and policy. Never weaken a leakage check to make the split succeed:

   ```bash
   python3 -m data_engineering.cli split \
     --manifest /tmp/opencode/phase3g_manifest.jsonl \
     --base-dir /path/to/authorised/dataset \
     --output-dir /tmp/opencode/phase3g_splits \
     --ratios 0.7 0.15 0.15 --seed 42 \
     --group-policy identity --force
   ```

7. Generate the required protocol, audit and consolidated readiness reports. Confirm zero hard overlaps, explicit class distribution, and no excluded sample without a recorded reason.
8. Only then construct a versioned `VisualExperimentConfig`, complete the dataset gate evidence, and obtain a scoped `TrainingAuthorization`. No step in this procedure generates authorization automatically.

---

## 6. Exclusion log

| Item | Exclusion reason |
|---|---|
| All 13 external registry candidates | Local availability `NOT_PRESENT`, licence acceptance absent, annotations absent, and registry status `BLOCKED` |
| DFDC and WildDeepfake | Licence/source verification explicitly `UNVERIFIED` in the existing registry |
| Synthetic fixtures | `research_use.allowed=false`; explicitly generated for software tests only |
| UI asset and generated Grad-CAM artifacts | Not dataset material and not labelled annotations |
| Any inferred directory/filename metadata | Prohibited without an explicit authoritative annotation contract |

---

## 7. Status summary

| Deliverable | Status | Evidence |
|---|---|---|
| Read-only local discovery | IMPLEMENTED AND TESTED | Repository, parent workspace, registry, manifests and media inventory inspected without writes to data |
| Candidate identity/source/licence record | IMPLEMENTED AND TESTED | Recorded above from the existing registry; no external source claim invented |
| Real dataset availability | BLOCKED | Zero eligible local real datasets found |
| Dataset authorization | BLOCKED | No accepted licence, permitted-use record, consent or provenance package |
| Dataset-specific adapter or manifest | NOT IMPLEMENTED | No real dataset adapter, manifest, hash or sample ID created |
| Onboarding execution | BLOCKED | No eligible dataset and no authorization |
| Original dataset modification | NOT IMPLEMENTED | No original dataset file was changed |
| Research use of synthetic fixtures | BLOCKED | Explicitly disallowed by registry and fixture metadata |

## 8. Exact next required action

Supply an authorized local dataset directory and the owner-approved identity, version, licence/terms acceptance, permitted-use scope, consent/provenance package, authoritative annotations and identity/source-video metadata. Until then, dataset onboarding for research remains `BLOCKED`.
