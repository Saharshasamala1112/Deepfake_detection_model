# Phase 3G.2A — DFDC Preview Implementation Report

**Verification date:** 2026-11-29  
**Branch:** `main`  
**HEAD:** `132add745e3b43fb8fddd43e0551214b990c211e`  
**Git state:** all Phase 3G.2A work is uncommitted; no commit, push, merge or branch switch was performed.

This report records a readiness-only DFDC Preview integration. Real DFDC Preview research remains `BLOCKED`. No dataset was downloaded, no terms were accepted, no owner was contacted, no account or IAM action was taken, no synthetic sample was treated as research data, no `TrainingAuthorization` was created, no training or held-out evaluation was run, and no protected checkpoint was written.

---

## 1. Status summary

| Capability | Status | Evidence |
|---|---|---|
| Official source review | IMPLEMENTED AND TESTED | Two authoritative URLs only; verified facts, assumptions and non-claims are separated in `docs/PHASE_3G_2A_DFDC_SPECIFICATION.md`. |
| Dedicated `dfdc-preview` adapter | IMPLEMENTED AND TESTED | `data_engineering/adapters/dfdc_preview.py` recognizes only supported layouts and rejects unknown, ambiguous, conflicting and unsafe metadata. |
| Additive adapter registration | IMPLEMENTED AND TESTED | `dfdc-preview` registered beside the existing `dfdc` and `forgerynet` stubs; FaceForensics++ commands unchanged. |
| Additive registry entry | IMPLEMENTED AND TESTED | `dfdc-preview` added with `status: BLOCKED`, `licence.accepted: false`, `local_availability.status: NOT_PRESENT` and `research_use.allowed: false`. |
| Scoped local discovery | IMPLEMENTED AND TESTED | Explicit root, environment variable and registry paths only; `NOT_PRESENT`, `PRESENT_BUT_INVALID`, `PRESENT_GOVERNANCE_BLOCKED` and `PRESENT` branches covered by tests. |
| Explicit metadata preservation | IMPLEMENTED AND TESTED | Labels, methods, IDs, filenames, source references, relationships and identity tokens come only from authoritative owner-supplied metadata; no inference or override is accepted. |
| SHA-256 and inventory checks | IMPLEMENTED AND TESTED | Source hashes, duplicates, missing files, contradictions, provenance gaps, official split overlaps and split overlap checks are exercised with synthetic fixtures. |
| Versioned frame preparation | IMPLEMENTED AND TESTED | Shared `data_engineering/video_frames.py` reused; deterministic bounded frames, timestamps, source-video IDs, config hash, versioned output and non-destructive behavior verified on synthetic videos. |
| Group-aware splitting | IMPLEMENTED AND TESTED | `dfdc-split` produces group-disjoint train/val/test manifests from explicit target-video/identity metadata and has no unknown-group escape hatch. |
| Governance and dataset gate | IMPLEMENTED AND TESTED | All twelve `core.training.gate` fields are mapped to explicit evidence; missing evidence produces `BLOCKED`. |
| Experiment gate refusal | IMPLEMENTED AND TESTED | No `TrainingAuthorization` is created; config, split, holdout, approval and dataset-term blockers are retained. |
| Five `dfdc-*` CLI commands | IMPLEMENTED AND TESTED | Machine-readable JSON, actionable errors and nonzero exit codes on invalid input; all five commands are registered. |
| Documentation set | IMPLEMENTED AND TESTED | Six Phase 3G.2A documents and the README workflow were added; relative-link validation checked 69 links across the README and Phase 3G.2A docs with 0 broken links. |
| Real DFDC Preview research | BLOCKED | No authorized local root, accepted terms, permitted-use evidence, provenance/consent package, authoritative annotations, leakage-safe real split or scoped written authorization was supplied. |
| Full DFDC competition integration | NOT IMPLEMENTED | Full DFDC is a separate 124K-video/eight-algorithm release; the existing `dfdc` stub remains untouched. |
| ForgeryNet integration | NOT IMPLEMENTED | ForgeryNet remains a separate future dataset; no Preview metadata was transferred. |
| Real training or benchmark run | NOT IMPLEMENTED | No optimizer step, held-out evaluation, EfficientNet/Xception comparison, metric table or research claim was produced. |
| Live DFDC API/frontend workflow | NOT IMPLEMENTED | Phase 3G.2A is a data-engineering and readiness CLI workflow; no UI or API behavior was changed. |

---

## 2. Authoritative source boundary

Only these two sources were used:

| ID | URL | Verified use |
|---|---|---|
| S1 | `https://ai.meta.com/datasets/dfdc/` | Official page dated `JUNE 25, 2020`; Preview/full-DFDC versions and access prerequisites. |
| S2 | `https://arxiv.org/abs/1910.08854` | `arXiv:1910.08854v2`, submitted `19 Oct 2019`, revised `23 Oct 2019`; Preview construction, `method_A`/`method_B`, `dataset.json`, filename relationships and clip counts. |

Verified official facts include:

- DFDC Preview is a distinct 5K-video release with two facial modification algorithms; full DFDC is a distinct 124K-video release with eight algorithms.
- The full dataset was used in a Kaggle competition; Preview access and full-DFDC access are not interchangeable.
- The paper names two methods, `method_A` and `method_B`, and does not disclose their algorithms to participants.
- `dataset.json` is at the dataset root and lists identities, train/test assignment and augmentations.
- Swapped-video filenames carry the swapped ID, target ID, target-video ID and clip ID in that order.
- The paper reports 4,464 unique training clips and 780 unique test clips after clipping and augmentation.
- The official sources state that actors entered into likeness-use agreements and that no public or social-media video data was used.

These are source facts, not local evidence. They do not establish accepted terms, a locally verified consent package, the rights of a specific copy, or permission to train.

---

## 3. Files added or changed

### Added

- `data_engineering/adapters/dfdc_preview.py`
- `data_engineering/dfdc_preview_onboarding.py`
- `tests/test_phase3g_2a.py`
- `docs/PHASE_3G_2A_DFDC_SPECIFICATION.md`
- `docs/PHASE_3G_2A_ONBOARDING_GUIDE.md`
- `docs/PHASE_3G_2A_METADATA_PROTOCOL.md`
- `docs/PHASE_3G_2A_VIDEO_FRAME_PROTOCOL.md`
- `docs/PHASE_3G_2A_GOVERNANCE_AUDIT.md`
- `docs/PHASE_3G_2A_IMPLEMENTATION_REPORT.md`

### Changed additively

- `data_engineering/adapters/__init__.py` — registers and exports the DFDC Preview adapter.
- `data_engineering/dataset_registry.json` — adds the `BLOCKED` `dfdc-preview` entry.
- `data_engineering/cli.py` — adds `dfdc-discover`, `dfdc-audit`, `dfdc-frames`, `dfdc-split` and `dfdc-readiness`.
- `data_engineering/__init__.py` — exports Phase 3G.2A onboarding functions.
- `tests/test_phase2.py` — adds `dfdc-preview` to the additive external-dataset expectation.
- `README.md` — documents the workflow, exact user inputs, CLI commands, links and continuing boundary.

No manifest schema, governance schema, writer, validator, split implementation, gate implementation, `VisualExperimentConfig`, experiment schema, preprocessing path, protected checkpoint or previously uncommitted work was replaced.

---

## 4. Verification record

| Check | Result |
|---|---|
| Pre-change full pytest baseline | 241 passed, 2 warnings |
| `python3 -m compileall -q data_engineering core` | no output; exit 0 |
| `python3 -m pytest -q tests/test_phase3g_2a.py` | 9 passed in 13.07s |
| Full `python3 -m pytest -q` | 250 passed, 2 warnings in 26.88s |
| Regression subset (`test_phase3g_1`, `test_adapters`, `test_phase2`, `test_manifest`, `test_splitting`, `test_phase3g`, `test_phase3c`, `test_training_evaluation`) | 111 passed in 6.31s |
| `git diff --check` | no output; exit 0 |
| Relative Markdown links in README and six Phase 3G.2A docs | 69 checked, 0 broken |
| CLI parser verification | 13 adapters and 20 commands registered; all five `dfdc-*` and four `ff-*` commands present |
| Registry verification | 15 entries; `registry_version: 2.0`; `dfdc-preview` is `BLOCKED`, `licence.accepted=false`, `local_availability.status=NOT_PRESENT`, `research_use.allowed=false` |
| Protected checkpoint hash, `best_model.pth` | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` |
| Protected checkpoint hash, `training/model.pth` | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` |

The two checkpoint hashes match the pre-change audit values. The working tree has 49 status entries: 36 tracked modified entries and 13 untracked entries. The tracked diff is 36 files changed with 2,695 insertions and 2,155 deletions. The count increase over the pre-change diff is from additive Phase 3G.2A documentation and test changes.

The regression run covers manifest `1.0`, registry/governance `2.0`, adapter contracts, group-aware splitting, leakage checks, Phase 3G readiness, Phase 3G.1 FaceForensics++ behavior, experiment gates and training-gate refusal. The one-logit `(B, 1)` model contract, higher-logit-means-`FAKE` convention, no-pretrained-download rule, explicit local checkpoints and `build_image_model("xception_style")` refusal were left unchanged and are covered by the full suite.

---

## 5. Synthetic verification boundary

All Phase 3G.2A videos and metadata are tiny locally generated software fixtures created in temporary directories. They verify parser behavior, discovery statuses, hashes, frames, splits, CLI JSON and refusal paths. They are not DFDC Preview samples, not research evidence, not authorized training data and never enter a protected split or benchmark claim.

Frame sample IDs retain the shared extractor's `FF_FRAME_` prefix; this is an implementation artifact and not a FaceForensics++ data claim. Provenance fields identify the actual synthetic DFDC-style source video.

---

## 6. Real-data blockers and exact user inputs

Real DFDC Preview research remains `BLOCKED` until the user supplies all of the following:

1. a personally reviewed terms record and exact permitted-use scope;
2. the DFDC Preview release through the documented AWS/IAM process and an explicit local root;
3. an opaque version for that specific local copy;
4. authoritative root `dataset.json` metadata and per-file annotations with explicit labels, `METHOD_A`/`METHOD_B` or `NOT_APPLICABLE`, target and swapped identities, target-video and clip IDs, licence, consent, collection source, provenance and grouping;
5. a provenance and consent package for that copy;
6. a protected group-disjoint split reference;
7. a versioned `VisualExperimentConfig` whose dataset, split, model and experiment IDs match the reviewed evidence;
8. a scoped written `TrainingAuthorization` after explicit approval;
9. an independently reviewed registry change from `BLOCKED`.

The adapter does not accept terms, infer permission, contact the owner, download data, create authorization or promote the registry entry.

---

## 7. Non-claims

- DFDC Preview is not treated as full DFDC, FaceForensics++ or ForgeryNet.
- Published actor-agreement statements are not treated as a locally verified consent record.
- No accuracy, precision, recall, F1, calibration, cross-dataset generalization, robustness, Indic-language or production-readiness result is claimed.
- No EfficientNet-B0 or Xception benchmark was executed.
- No real held-out set was accessed and no protected checkpoint was modified.
- No model localization, audio, temporal, webcam or multimodal capability was added by this phase.

---

## 8. Next step

The next step is `BLOCKED` until the user supplies the nine items in section 6. After independent review, the read-only `dfdc-discover`, `dfdc-audit`, `dfdc-frames`, `dfdc-split` and `dfdc-readiness` workflow can be repeated against the authorized root. A separate, explicitly approved experiment may then be checked with the existing experiment gate; passing documentation gates alone would not establish research validity.
