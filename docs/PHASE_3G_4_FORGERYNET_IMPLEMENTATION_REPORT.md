# Phase 3G.4 — Final Engineering Report

**Verification date:** 2026-12-01  
**Scope:** ForgeryNet official-source review, conservative integration-readiness tooling, governance/registry additive update and synthetic-only verification. No training phase.

This report uses only the required status labels. Successful synthetic tests do not establish research eligibility. No real ForgeryNet data was downloaded, opened, accepted, authorized, trained on or evaluated.

---

## 1. What was implemented

| Item | Status | Detail |
|---|---|---|
| Official-source review | IMPLEMENTED AND TESTED | Reviewed `https://yinanhe.github.io/projects/forgerynet`, `https://github.com/yinanhe/ForgeryNet`, `https://opendatalab.com/OpenDataLab/ForgeryNet` and `https://arxiv.org/abs/2103.05630`; OpenDataLab content was unreadable and is recorded as BLOCKED. |
| ForgeryNet read-only adapter | IMPLEMENTED AND TESTED | Added `data_engineering/adapters/forgerynet.py` with scoped discovery, layout/checksum/official-line checks, explicit annotation mapping and no download/acceptance/inference. |
| ForgeryNet onboarding orchestration | IMPLEMENTED AND TESTED | Added `data_engineering/forgerynet_onboarding.py` with discovery, inventory, governance, dataset-gate and experiment-gate readiness composition. |
| CLI, adapter, package wiring | IMPLEMENTED AND TESTED | Registered the adapter and added `forgerynet-discover`, `forgerynet-audit`, `forgerynet-readiness`; command help is machine-readable. |
| Additive registry update | IMPLEMENTED AND TESTED | Existing `forgerynet` registry entry remains `BLOCKED`, `licence.accepted: false`, local availability `NOT_PRESENT`; added the four official sources and a caller-checksum manual step. |
| Phase 3G.4 documentation | IMPLEMENTED AND TESTED | Added specification, onboarding guide, metadata protocol, governance audit, integrity report and this report. |
| Real ForgeryNet integration | BLOCKED | No authorized local root, authoritative annotations, verified checksum manifest, accepted terms, consent/provenance package, protected split or scoped authorization exists. |
| Training/fine-tuning/evaluation | NOT IMPLEMENTED | No optimizer step, model comparison, metric table, accuracy claim or generalization claim was produced. |

---

## 2. What was tested

| Item | Status | Result |
|---|---|---|
| Focused Phase 3G.4 tests | IMPLEMENTED AND TESTED | `pytest tests/test_phase3g_4.py -q` — 8 passed. |
| Full Python suite | IMPLEMENTED AND TESTED | `pytest -q` — 258 passed, 2 warnings. |
| Compile check | IMPLEMENTED AND TESTED | `python3 -m py_compile data_engineering/adapters/forgerynet.py data_engineering/forgerynet_onboarding.py data_engineering/cli.py data_engineering/adapters/__init__.py data_engineering/__init__.py` — exit 0. |
| Protected checkpoint hash verification | IMPLEMENTED AND TESTED | Both hashes unchanged. |
| Markdown relative-link check | IMPLEMENTED AND TESTED | 105 relative links checked, 0 broken. |
| CLI help check | IMPLEMENTED AND TESTED | `python3 -m data_engineering.cli --help` includes the three ForgeryNet commands. |
| Baseline before Phase 3G.4 code/tests in this session | IMPLEMENTED AND TESTED | 250 passed, 2 warnings. |

The two warnings are unchanged third-party deprecations in `starlette/formparsers.py` and `starlette/testclient.py`.

---

## 3. What was verified against actual local ForgeryNet files

| Item | Status | Detail |
|---|---|---|
| `INDICDEEPGUARD_FORGERYNET_ROOT` | BLOCKED | Unset. |
| Documented candidate roots | BLOCKED | `data`, `datasets`, `dataset`, `ForgeryNet`, `forgerynet` and parent `data` absent. |
| Registry local paths | BLOCKED | `forgerynet.local_availability.paths` is empty. |
| Real ForgeryNet media/list files | BLOCKED | None present, opened, hashed or used as research data. |
| Synthetic fixture checks | IMPLEMENTED AND TESTED | Tiny locally generated files exercised discovery states, checksum handling, official-line cross-checks, governance blockers and gates. |

---

## 4. What remains unverified

| Item | Status |
|---|---|
| Authorized local copy obtained through documented route | BLOCKED |
| Caller-verified checksum manifest for the exact local copy | BLOCKED |
| Terms acceptance and permitted-use scope | BLOCKED |
| Per-file licence, consent and provenance evidence | BLOCKED |
| Authoritative official list files and per-file annotations | BLOCKED |
| Explicit binary/triple/16-class labels and manipulation traceability | BLOCKED |
| Identity/source-group metadata and leakage-clean protected split | BLOCKED |
| AVSpeech identity ambiguity and validation/test overlap handling | BLOCKED |
| Scoped written authorization and independent review | BLOCKED |

---

## 5. Governance status

**BLOCKED.** The `forgerynet` registry entry remains `BLOCKED` with `licence.accepted: false`, `local_availability.status: NOT_PRESENT`, and `access.status: PUBLIC_DOWNLOAD_TERMS_REQUIRED`. Official facts are recorded; terms were not accepted, no access was requested and no research permission was inferred.

---

## 6. Dataset integrity and leakage findings

**BLOCKED.** No real ForgeryNet files were available for hashing, duplicate detection, identity/source overlap checks or split preparation. The adapter and onboarding code block missing checksums, mismatched checksums, missing official-line evidence, contradictory labels, missing group metadata and official-split overlaps. No research split was created or overwritten.

---

## 7. Experiment readiness status

**BLOCKED.** Readiness tooling composes the existing twelve-check dataset gate and the existing Phase 3C experiment gate. With no authorized local data, no accepted terms, no provenance/consent package, no protected split and no `VisualExperimentConfig`/`TrainingAuthorization`, the expected result is blocked. No gate was weakened.

---

## 8. Training or benchmark performed

**NOT IMPLEMENTED.** No training, fine-tuning, held-out evaluation, metric computation, model comparison or generalization claim was performed.

---

## 9. Protected checkpoint hash verification

| File | SHA-256 | Status |
|---|---|---|
| `best_model.pth` | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` | IMPLEMENTED AND TESTED |
| `training/model.pth` | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` | IMPLEMENTED AND TESTED |

Both hashes match the prior audit; neither file was modified.

---

## 10. Test counts and regression results

| Check | Result |
|---|---|
| Baseline full suite before Phase 3G.4 | 250 passed, 2 warnings |
| Focused Phase 3G.4 suite | 8 passed |
| Final full suite | 258 passed, 2 warnings |
| Compile check | IMPLEMENTED AND TESTED |
| Markdown relative links | 105 checked, 0 broken |

---

## 11. Git branch, HEAD and working-tree changes

| Item | Value |
|---|---|
| Branch | `main` |
| Upstream | `origin/main` |
| HEAD | `132add745e3b43fb8fddd43e0551214b990c211e` |
| Working-tree entries before this status capture | 49 status entries (36 tracked modified, 13 untracked) |
| Phase 3G.4 changes in this session | Added ForgeryNet adapter/onboarding/tests/docs and made additive wiring/registry updates; no commit, push, merge, rebase, reset, clean, stash or branch switch |

All earlier uncommitted user work remains preserved.

---

## 12. Exact next action required from the user

Next action: **BLOCKED** until the user personally supplies:

1. an authorized local ForgeryNet root obtained through the documented official route;
2. a caller-verified checksum manifest for that exact local copy;
3. authoritative official list files and a per-file owner annotation file naming the exact list line for every sample;
4. explicit labels, manipulation methods, opaque identity/original-source/source-video/split-group metadata and split assignments;
5. licence, consent, collection-source, dataset-version and annotation-provenance evidence for the copy;
6. a protected group-disjoint split and leakage report covering identity and AVSpeech ambiguity;
7. a versioned `VisualExperimentConfig` and scoped written `TrainingAuthorization` after explicit approval;
8. independent review before promoting the `forgerynet` registry entry from `BLOCKED`.

After these exist, rerun the read-only `forgerynet-*` workflow. No training, held-out evaluation or benchmark should start without a separate, explicitly approved decision.
