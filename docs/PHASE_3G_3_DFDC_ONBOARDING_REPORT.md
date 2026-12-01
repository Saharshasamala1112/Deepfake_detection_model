# Phase 3G.3 — DFDC Preview Onboarding Report

**Verification date:** 2026-11-29  
**Finding:** `BLOCKED — DATASET_NOT_PRESENT`  
**Official access reference:** `https://ai.meta.com/datasets/dfdc/`

This phase attempted to onboard an officially obtained, locally available DFDC Preview copy using the Phase 3G.2A implementation. No authorized local copy was found. No dataset was downloaded, scraped, accepted, contacted for, uploaded, trained on or evaluated. The only changes in this phase are the requested documentation reports.

---

## 1. Initial repository audit

| Check | Result |
|---|---|
| Repository path | Confirmed as the expected IndicDeepGuard repository. |
| Branch | `main` |
| Upstream | `origin/main` |
| HEAD | `132add745e3b43fb8fddd43e0551214b990c211e` |
| Working tree | 49 status entries: 36 tracked modified entries and 13 untracked entries; all Phase 2–3G.2A work remains uncommitted. |
| Baseline full test suite | 250 passed, 2 warnings, before any Phase 3G.3 documentation was added. |
| `best_model.pth` SHA-256 | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` |
| `training/model.pth` SHA-256 | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` |
| Checkpoint integrity | Both hashes match the Phase 3G.2A audit values; neither file was modified. |

No commit, push, merge, rebase, reset, clean, stash, branch switch, sudo use or system-wide installation was performed.

---

## 2. Phase 3G.2A implementation inspected

| Component | Inspection result |
|---|---|
| `data_engineering/adapters/dfdc_preview.py` | Present; defines `DfdcPreviewAdapter`, scoped root discovery, strict `dataset.json` parsing, strict annotation parsing, path-safety checks, SHA-256 hashing and non-inference rules. |
| `data_engineering/dfdc_preview_onboarding.py` | Present; provides discovery, inventory, training-readiness, experiment-readiness and onboarding-audit functions. Its module contract states that it is read-only with respect to source media. |
| `data_engineering/dataset_registry.json` | `dfdc-preview` remains `BLOCKED`; licence is unverified and unaccepted; local availability has no path; research use is disallowed. |
| DFDC Preview CLI commands | `dfdc-discover`, `dfdc-audit`, `dfdc-frames`, `dfdc-split` and `dfdc-readiness` are registered. Actual `--help` output was inspected before any command consideration; no arguments were invented. |
| `tests/test_phase3g_2a.py` | Present; nine synthetic-only tests cover discovery, metadata refusal, hashes, frames, splits, gates and CLI exit codes. |
| `docs/PHASE_3G_2A_IMPLEMENTATION_REPORT.md` | Present; records readiness tooling as implemented and tested and real DFDC Preview research as `BLOCKED`. |

No Phase 3G.2A file was overwritten or weakened.

---

## 3. Local dataset location

`INDICDEEPGUARD_DFDC_PREVIEW_ROOT` was unset. Only the documented project locations and configured environment were checked:

| Candidate | Result |
|---|---|
| `INDICDEEPGUARD_DFDC_PREVIEW_ROOT` | Not configured |
| Repository `data/` | Missing |
| Repository `datasets/` | Missing |
| Repository `dataset/` | Missing |
| Repository `DFDC/` | Missing |
| Repository `dfdc_preview/` | Missing |
| Parent workspace `data/` | Missing |

No broad filesystem walk, personal-directory scan, download or guessed dataset root was performed.

The existing `discover_dataset(None)` helper was then called read-only. It returned:

- discovery status: `NOT_PRESENT`;
- search scope: `explicit argument, environment variable and registry paths only`;
- examined paths: none;
- registry `local_availability.paths`: empty.

---

## 4. CLI help inspected

Actual help was read before commands were considered:

- `dfdc-discover` requires `--annotation-path` and `--output-dir`; `--root`, `--authorization-path`, `--dataset-version` and `--dataset-source` are optional.
- `dfdc-audit` requires `--manifest` and `--output-dir`; `--base-dir`, `--root` and `--authorization-path` are optional.
- `dfdc-readiness` requires `--manifest` and `--output`; `--base-dir`, `--root`, `--authorization-path`, `--split-dir`, `--split-reference` and `--experiment-config` are optional.

Because no dataset root, manifest or annotations exist, no `dfdc-*` execution command was run. Running them would only create empty or failing output artifacts and would not add evidence.

---

## 5. Discovery and inventory findings

| Item | Finding |
|---|---|
| Dataset root and expected structure | Not assessed; no configured root. |
| Root `dataset.json` presence and parseability | Not assessed; no file available. |
| Locally available videos | 0 |
| Authoritative real labels | 0 |
| Authoritative fake labels | 0 |
| `METHOD_A` annotations | 0 available |
| `METHOD_B` annotations | 0 available |
| `NOT_APPLICABLE` method annotations | 0 available |
| Original-source relationships | Not assessed; no authoritative metadata. |
| Target-video relationships | Not assessed; no authoritative metadata. |
| Identity and split-group metadata | Not assessed; no authoritative metadata. |
| Missing metadata count | Not assessed; zero records were available to count. |
| Invalid/excluded records | 0; no records were discovered or silently skipped. |
| Duplicate sample IDs | Not assessed; zero records. |
| Duplicate or conflicting file hashes | Not assessed; zero source files. |
| Conflicting labels | Not assessed; zero authoritative labels. |
| Missing or conflicting annotations | Not assessed; no annotation file was supplied. |
| File sizes, formats and readable video metadata | Not assessed; no source video was available. |
| Metadata referring outside the dataset root | Not assessed; no paths were parsed or resolved. |
| Path traversal and absolute-path rejection | Implemented in the Phase 3G.2A adapter and covered synthetically; no real paths were evaluated in this phase. |

Labels were not inferred from filenames or visual content. No synthetic fixture was counted as a DFDC sample.

---

## 6. Read-only behavior

The following actions were read-only: environment inspection, documented candidate-directory checks, registry inspection, CLI help inspection, read-only discovery/readiness probes, source-code inspection, test execution and hash verification.

No source video, original metadata, annotation file, split file, registry entry, manifest, checkpoint or protected artifact was created, modified or overwritten. No research split was proposed because no metadata exists to group it safely.

---

## 7. User action required

The user must obtain DFDC Preview through the official Meta access route and then supply, without agent inference:

1. an authorized local root through `--root` or `INDICDEEPGUARD_DFDC_PREVIEW_ROOT`;
2. an opaque version for that specific local copy;
3. root `dataset.json` and authoritative per-file annotations with explicit labels, methods, target/swapped identities, target-video and clip IDs;
4. licence, consent, collection source, provenance and grouping evidence;
5. a personally recorded terms-acceptance and permitted-use scope;
6. a protected group-disjoint split reference;
7. a versioned `VisualExperimentConfig` matching the reviewed dataset, split, model and experiment;
8. a scoped written `TrainingAuthorization` after explicit approval;
9. an independently reviewed registry change from `BLOCKED`.

Until these exist, real-data visual experiments are `BLOCKED`. See `docs/PHASE_3G_3_DFDC_GOVERNANCE_AUDIT.md`, `docs/PHASE_3G_3_DFDC_INTEGRITY_REPORT.md` and `docs/PHASE_3G_3_EXPERIMENT_READINESS.md`.
