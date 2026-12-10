# Phase 3J — Dataset Inventory

**Status:** IMPLEMENTED AND TESTED (read-only audit); every dataset BLOCKED  
**Date:** 2026-12-09  
**Branch:** `main`  
**HEAD:** `368a1a6`

## 1. Scope and Method

A bounded, read-only inventory was performed:

- Repository root and its tracked/untracked contents.
- The three documented environment-variable slots: `INDICDEEPGUARD_DFDC_PREVIEW_ROOT`, `INDICDEEPGUARD_FACEFORENSICS_ROOT`, `INDICDEEPGUARD_FORGERYNET_ROOT` (all **unset**).
- Registry `local_availability.paths` for every dataset entry (all **empty**).
- The immediate parent directory `/home/saharsha/ip-2` for the documented candidate names `data`, `datasets`, `dataset`, `ForgeryNet`, `forgerynet`, `DFDC`, `dfdc`, `faceforensics`, `FaceForensics` (all **absent**).
- Repo-wide search for media (`*.mp4`, `*.avi`, `*.mkv`, `*.mov`, `*.webm`) and archive (`*.zip`, `*.tar`, `*.gz`, `*.7z`) files, excluding `.git`, `venv311`, `frontend-react/node_modules` and `__pycache__`: **zero files**.

No broad filesystem search was performed and no personal directory was inspected.

## 2. Environment Slots

| Variable | State |
|---|---|
| `INDICDEEPGUARD_DFDC_PREVIEW_ROOT` | unset |
| `INDICDEEPGUARD_FACEFORENSICS_ROOT` | unset |
| `INDICDEEPGUARD_FORGERYNET_ROOT` | unset |

## 3. Per-Dataset Inventory

| Dataset | Registry ID | Local root | Media files | Labels | Metadata/provenance | Checksums | Variant established |
|---|---|---|---|---|---|---|---|
| DFDC Preview | `dfdc-preview` | NOT PRESENT | none | none | none | none | no |
| DFDC (full) | `dfdc` | NOT PRESENT | none | none | none | none | no |
| FaceForensics++ | `faceforensics++` | NOT PRESENT | none | none | none | none | no |
| ForgeryNet | `forgerynet` | NOT PRESENT | none | none | none | none | no |
| Swecha/community corpus | `swecha-corpus` | NOT PRESENT | none | none | none | none | no |

Existing discovery results (bounded to explicit, environment and registry paths):

```
dfdc-preview    -> NOT_PRESENT
faceforensics++ -> NOT_PRESENT
forgerynet      -> NOT_CONFIGURED / BLOCKED - DATASET_NOT_PRESENT
```

## 4. Repository Contents That Are Not Datasets

- `examples/synthetic_files/` and `examples/synthetic_manifest.jsonl`: generated software-test fixtures (flat-colour images), registered as `synthetic_test_fixture` with `research_use.allowed = false`.
- `outputs/`: Grad-CAM/preview artifacts produced by the image API on synthetic uploads during software testing. Not dataset material.
- `best_model.pth`, `training/model.pth`: model checkpoints, not data.
- `test_video_real.py`: a manual experimental-scoring script that takes a caller-supplied video path; it contains no video and no dataset reference.

## 5. DFDC Acquisition Claim Resolution

The "DFDC collection and integration" previously reported corresponds to:

- an **adapter** for DFDC Preview (`data_engineering/adapters/dfdc_preview.py`, `DATASET_ID = "dfdc-preview"`),
- **onboarding/documentation/governance tooling** (`dfdc_preview_onboarding.py`, Phase 3G.2A/3G.3 documents),
- generic adapter knowledge of the full-DFDC layout (`dfdc_train_part_*/<video>.mp4 with metadata.json / train.csv`).

It does **not** correspond to an actual local DFDC Preview copy, a full DFDC copy, or a partial archive. No downloader is present: the adapter explicitly "never downloads data, accepts terms, creates accounts, contacts" anyone. **No dataset was acquired.**

## 6. Conclusion

No real deepfake dataset exists in this checkout or at any configured/documented local root. The Phase 3I report's BLOCKED state is unchanged and is now independently re-confirmed.
