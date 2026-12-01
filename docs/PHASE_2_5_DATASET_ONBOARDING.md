# IndicDeepGuard Phase 2.5 — First Real Dataset Onboarding and Validation

**Date:** 2026-11-29  
**Branch:** `main...origin/main`  
**Overall status:** `BLOCKED` — no user-supplied real dataset was found in the inspected local scope.

This report follows the Phase 2.5 instruction to **inspect first and stop safely** when no real dataset exists. No integration was invented, no metadata was inferred, and no manifest, adapter implementation or split was fabricated.

Only the permitted status labels are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## Stage outcome summary

| Stage | Status | Outcome |
|---|---|---|
| 1. Discover local dataset | `IMPLEMENTED AND TESTED` | Read-only inspection completed; no real dataset found |
| 2. Verify dataset eligibility | `BLOCKED` | No dataset identity, source, licence, consent or provenance supplied |
| 3. Implement adapter | `NOT IMPLEMENTED` | No dataset format to inspect; no adapter added |
| 4. Generate and audit manifest | `NOT IMPLEMENTED` | No dataset-specific manifest created |
| 5. Prepare research splits | `NOT IMPLEMENTED` | No real records or grouping metadata to split |
| 6. Training readiness smoke tests | `NOT IMPLEMENTED` | No real data supplied; Phase 2 synthetic baseline unchanged |
| 7. Deliverables | `PARTIALLY IMPLEMENTED` | Discovery report and registry update delivered; dataset-dependent artifacts intentionally absent |

---

## 1. Dataset discovered

**Status: `BLOCKED`**

No real research dataset was discovered.

- Dataset identity: `UNKNOWN`
- Dataset version: `UNKNOWN`
- Authoritative source: not supplied
- Dataset-specific manifest: not supplied
- Dataset-specific annotation files: not supplied
- Dataset-specific licence/consent records: not supplied

The only structured annotation-like file in the repository is
`examples/synthetic_manifest.jsonl`, explicitly documented in `examples/README.md`
as locally generated software-test data with `dataset_source=SYNTHETIC_TEST_FIXTURE`.
It is **not** a research dataset.

Two path names under `/home/saharsha` matched "swecha" (`~/.config/swecha` and
`~/viswam/swecha-cli`); they are configuration/tool directories, not dataset copies.
Their contents were not treated as dataset material and were not inspected for
private media.

---

## 2. Dataset provenance

**Status: `BLOCKED`**

No provenance was supplied for a real dataset. There is no dataset owner statement,
source URL, release version, acquisition date, checksum catalogue, annotation
provenance or sample/source mapping available locally.

Phase 2 registry source claims remain unchanged; they are documentation of
authoritative pages read earlier and are **not** evidence that any dataset is
locally available or permitted. No legal eligibility is claimed from a README.

---

## 3. Local directory and structure

**Status: `IMPLEMENTED AND TESTED`** (read-only inspection).

Inspected scope:

- the full repository tree, excluding `.git`, `frontend-react/node_modules` and `venv311`;
- the immediate parent workspace directory names;
- repository symlinks.

Findings:

- No `data/`, `datasets/` or named dataset directory exists.
- No symlink points to an external dataset.
- No train/validation/test folder convention containing real data exists.
- No real annotation directory exists.

File counts and formats observed:

| Path | Count | Nature |
|---|---:|---|
| `examples/synthetic_files/*.png` | 12 | Generated flat-colour fixtures, 205–206 bytes each; explicitly synthetic |
| `examples/synthetic_manifest.jsonl` | 1 | Synthetic software-test manifest, 12 records |
| `frontend-react/src/assets/hero.png` | 1 | UI asset, 68 bytes |
| `outputs/indicdeepguard_upload_m7f1u1qj_gradcam.jpg` | 1 | Generated Grad-CAM artifact, 290,183 bytes |
| Real image/video/audio files | 0 | None found |
| Real annotation JSON/JSONL/CSV/TSV files | 0 | None found |

No dataset file was opened, copied, moved, renamed or deleted.

---

## 4. Licence and consent status

**Status: `BLOCKED`**

- Repository `LICENSE` is the MIT **software** licence. It does not cover any dataset.
- No dataset-specific licence, terms version, permitted-use statement or redistribution restriction was supplied.
- No consent record, data-owner authorisation or language/dialect metadata was supplied.
- No licence was accepted and no external account or owner was contacted.

All 13 external dataset entries in `data_engineering/dataset_registry.json` remain `BLOCKED`; the synthetic fixture entry remains software-only with `research_use.allowed=false`.

---

## 5. Actual record counts

**Status: `IMPLEMENTED AND TESTED`** (inspection result).

| Category | Count |
|---|---:|
| Real dataset records | 0 |
| Real dataset media files | 0 |
| Real dataset annotation records | 0 |
| Synthetic manifest records (not research data) | 12 |
| Synthetic PNG fixtures (not research data) | 12 |
| Non-dataset UI/Grad-CAM images | 2 |

No record was created and no record count was inferred from filenames.

---

## 6. Annotation quality

**Status: `NOT IMPLEMENTED`** for a real dataset.

No real annotation file exists, so there is nothing to assess for:

- explicit labels;
- manipulation categories;
- original source-video identifiers;
- identity or speaker tokens;
- existing split assignments;
- licence/consent references;
- language/dialect metadata.

The synthetic fixture manifest remains valid for software verification only; its labels are fixture-generator metadata, not deepfake annotations.

---

## 7. Adapter implementation

**Status: `NOT IMPLEMENTED`**

No adapter was added or completed because no real dataset directory or annotation format was available to inspect.

The existing `GenericFolderAdapter` remains `IMPLEMENTED AND TESTED` from Phase 1 for local layouts with explicit annotations. All named external adapters remain availability stubs and `BLOCKED`, as recorded in the Phase 2 registry. No adapter test was fabricated; no synthetic real-dataset adapter was invented.

---

## 8. Manifest validation

**Status: `NOT IMPLEMENTED`** for a real dataset.

No dataset-specific JSONL manifest was generated. The Phase 2 synthetic baseline is unchanged:

```text
governance: BLOCKED; technically_valid 12; research_eligible 0
```

No hashes, paths, labels or provenance values were invented to produce an integration artifact. Schema version remains `1.0`; no migration was justified or performed.

---

## 9. Duplicate detection

**Status: `NOT IMPLEMENTED`** for a real dataset.

No real hashes were computed because no real media was supplied. The Phase 1 duplicate-hash machinery remains available and tested with synthetic fixtures. It will be applied only when real files and their manifests exist.

---

## 10. Research eligibility

**Status: `BLOCKED`**

Research eligibility cannot be established without:

1. an identified dataset and version;
2. an authoritative source;
3. dataset-specific licence/permitted-use documentation;
4. explicit annotation provenance;
5. identity/source grouping metadata;
6. consent documentation where applicable.

The consolidated Phase 2 research report therefore remains `BLOCKED` with zero research-eligible samples. No sample was promoted to research-eligible in Phase 2.5.

---

## 11. Split statistics

**Status: `NOT IMPLEMENTED`**

No `train_manifest.jsonl`, `val_manifest.jsonl`, `test_manifest.jsonl` or `split_report.json` was generated for a real dataset.

Reason: there are no real records, no explicit identity/speaker/source-video metadata and no authoritative existing split assignments. Creating random sample-level splits would violate the Phase 1/2 no-silent-fallback rule.

---

## 12. Leakage checks

**Status: `NOT IMPLEMENTED`** for a real dataset.

No source-video, identity, split-group or duplicate-hash leakage check was run because no real split exists. The Phase 2 leakage detection code remains available and tested with synthetic fixtures.

---

## 13. Data-loader smoke-test results

**Status: `NOT IMPLEMENTED`** for a real dataset.

No real-data loader smoke test was run because no real image manifest exists. No optimizer step was executed. No checkpoint was loaded with unsafe options or modified.

Phase 2 confirmed that `ManifestImageDataset` can yield a batch from synthetic fixtures without optimization; that baseline remains valid and is still covered by the test suite.

---

## 14. Blockers

| Blocker | Status | Exact reason |
|---|---|---|
| Real dataset presence | `BLOCKED` | No authorised local dataset directory or media found in the inspected scope |
| Dataset identity/version | `BLOCKED` | Not supplied; remains `UNKNOWN` |
| Authoritative source | `BLOCKED` | No source statement supplied for a local copy |
| Licence/permitted use | `BLOCKED` | No dataset-specific licence or terms supplied; repository MIT licence covers software only |
| Redistribution restrictions | `BLOCKED` | Not supplied |
| Annotation provenance | `BLOCKED` | No annotation file supplied |
| Source-video/identity/speaker metadata | `BLOCKED` | No grouping metadata supplied |
| Existing split assignments | `BLOCKED` | Not supplied |
| Consent documentation | `BLOCKED` | Not supplied |
| Adapter/manifest/split/loader work | `NOT IMPLEMENTED` | Blocked by the absence of a real dataset |

### What you must supply manually

1. An explicit local path to the authorised dataset, with dataset name and version.
2. Dataset documentation identifying the authoritative source and exact licence/terms version.
3. A written statement of permitted research use and redistribution restrictions.
4. Authoritative annotation files with explicit labels, manipulation types, original source-video IDs and identity/speaker tokens.
5. Consent documentation where applicable, especially for community data.
6. Existing train/validation/test assignments, if the dataset defines them.
7. Confirmation that you personally completed any required access/terms steps.

After that, explicit approval is required before any data transfer or ingestion action.

---

## 15. Files created and modified

Created:

- `docs/PHASE_2_5_DATASET_ONBOARDING.md` — this report.

Modified:

- `data_engineering/dataset_registry.json` — added a `phase_2_5_inspection` record; all dataset statuses and policy fields unchanged.
- `README.md` — Phase 2.5 status link and honest note (see final file state).

Not created because no dataset exists:

- dataset-specific adapter;
- dataset-specific manifest;
- dataset audit report;
- split manifests or split report;
- adapter tests using synthetic real-dataset fixtures.

---

## 16. Git status

**Status: `IMPLEMENTED AND TESTED`** (read-only observation).

- Branch: `main...origin/main`.
- No commit, push, branch switch or remote modification was made.
- All Phase 0–2 changes remain uncommitted for review.
- Phase 2.5 adds only documentation plus the registry inspection record.

---

## 17. Checkpoint integrity

**Status: `IMPLEMENTED AND TESTED`**.

| Checkpoint | SHA-256 | Size |
|---|---|---:|
| `best_model.pth` | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` | 16,334,009 bytes |
| `training/model.pth` | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` | 36,617 bytes |

Both hashes match the Phase 2 baseline. No checkpoint was written, deleted or overwritten. `training/model.pth` was not unsafely loaded.

---

## 18. Exact commands for reproducing the work

All commands were run read-only from the repository root unless noted.

```bash
ls -la
find . -maxdepth 4 -type d -not -path './.git/*' -not -path './frontend-react/node_modules/*' -not -path './__pycache__/*' -not -path '*/__pycache__/*' | sort
find . -type f \( -iname '*.json' -o -iname '*.jsonl' -o -iname '*.csv' -o -iname '*.tsv' -o -iname '*.txt' -o -iname '*.md' -o -iname '*.yaml' -o -iname '*.yml' \) -not -path './.git/*' -not -path './frontend-react/node_modules/*' -printf '%p %s bytes\n' | sort
find . -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.mp4' -o -iname '*.wav' -o -iname '*.flac' \) -not -path './.git/*' -not -path './frontend-react/node_modules/*' -not -path './venv311/*' -printf '%p %s bytes\n' | sort
find . -type f \( -iname '*manifest*' -o -iname '*annotation*' -o -iname '*label*' -o -iname '*license*' -o -iname '*licence*' -o -iname '*consent*' -o -iname '*protocol*' -o -iname '*metadata*' \) -not -path './.git/*' -not -path './frontend-react/node_modules/*' -not -path './venv311/*' -printf '%p %s bytes\n' | sort
find .. -maxdepth 2 -type d -not -path '*/.git*' -not -path '*/node_modules*' | sort
find /home/saharsha -maxdepth 2 -type d \( -iname '*dataset*' -o -iname '*deepfake*' -o -iname '*faceforensics*' -o -iname '*celeb*' -o -iname '*dfdc*' -o -iname '*asvspoof*' -o -iname '*swecha*' -o -iname '*wavefake*' -o -iname '*forgerynet*' -o -iname '*lav-df*' \) -not -path '*/node_modules/*' -not -path '*/.git/*' 2>/dev/null | sort
find . -type l -not -path './.git/*' -not -path './frontend-react/node_modules/*' -not -path './venv311/*' -printf '%p -> %l\n' | sort
sha256sum best_model.pth training/model.pth
python3 -m data_engineering.cli registry
git status --short --branch
git diff --exit-code -- best_model.pth training/model.pth
git diff --check
python3 -m pytest -q
```

Observed key results:

```text
registry_version 2.0; entries 14; BLOCKED 13; IMPLEMENTED AND TESTED 1
best_model.pth  acca0ec...b3cb
training/model.pth 17ae07c...0008
77 passed, 2 warnings
CHECKPOINTS_UNCHANGED
DIFF_CHECK_OK
```

No command in this phase downloaded data, accepted a licence, contacted an owner, trained a model, transferred data or modified a checkpoint.
