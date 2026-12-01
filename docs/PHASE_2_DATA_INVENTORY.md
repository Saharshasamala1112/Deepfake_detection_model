# IndicDeepGuard Phase 2 — Repository and Data Inventory

**Status: IMPLEMENTED AND TESTED** (read-only inventory and documentation).  
**Research data status: BLOCKED** — no real dataset was found in this checkout.

This document records what was actually present when Phase 2 began. It does not
download data, accept licences, contact dataset owners or make performance
claims.

---

## 1. Scope and method

The inventory was produced with read-only shell/file inspection and authoritative
web-page reads. No dataset download, access request, credential use, or external
upload was performed.

Date of inventory: 2026-11-28.  
Branch observed: `main...origin/main`. Many Phase 0/Phase 1 changes were already
uncommitted; no commit, push, branch switch or remote modification was made.

---

## 2. Real dataset directories

No `data/`, `datasets/` or named dataset directory was found. Specifically, no
local copy was found for:

- FaceForensics++
- Celeb-DF v2
- DFDC
- DeeperForensics-1.0
- WildDeepfake
- ForgeryNet
- ASVspoof 2019
- ASVspoof 2021
- WaveFake
- FakeAVCeleb
- LAV-DF
- Swecha Corpus
- licence-verified Telugu speech resources

No `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.wav`, `.mp3`, `.flac`, `.aac`,
`.ogg` or `.m4a` file was found in the repository outside
`frontend-react/node_modules`.

**Conclusion:** all named external dataset adapters remain `BLOCKED`.

---

## 3. Locally present data

### Synthetic fixtures

`examples/synthetic_files/` contains exactly 12 locally generated PNG files:

| File | Bytes |
|---|---:|
| `SYNTH_001_F.png` | 206 |
| `SYNTH_001_R.png` | 206 |
| `SYNTH_002_F.png` | 206 |
| `SYNTH_002_R.png` | 206 |
| `SYNTH_003_F.png` | 206 |
| `SYNTH_003_R.png` | 206 |
| `SYNTH_004_F.png` | 205 |
| `SYNTH_004_R.png` | 206 |
| `SYNTH_005_F.png` | 205 |
| `SYNTH_005_R.png` | 206 |
| `SYNTH_006_F.png` | 205 |
| `SYNTH_006_R.png` | 205 |

`examples/synthetic_manifest.jsonl` contains 12 schema-`1.0` records with
explicit synthetic labels, identity/source/group tokens and
`dataset_source=SYNTHETIC_TEST_FIXTURE`. These are flat-colour software-test
images, not deepfakes and not research data.

### Other image files

- `frontend-react/src/assets/hero.png` — a UI asset.
- `outputs/indicdeepguard_upload_m7f1u1qj_gradcam.jpg` — a generated Grad-CAM
  artifact from earlier software verification.

Neither is dataset material.

---

## 4. Storage and environment

Observed storage:

```text
Filesystem      Size  Used Avail Use% Mounted on
/dev/sda2       460G  213G  224G  49% /
```

Repository size excluding `.git` and `frontend-react/node_modules`: about 21 MB.  
`frontend-react/node_modules`: about 123 MB.

Installed Python packages observed:

| Package | Version |
|---|---|
| OpenCV (`cv2`) | 5.0.0 |
| NumPy | 2.2.4 |
| PyTorch | 2.14.1+cpu |
| torchvision | 0.29.1+cpu |
| FastAPI | 0.111.0 |
| Uvicorn | 0.30.1 |
| pytest | 8.3.2 |
| Pillow (`PIL`) | 11.1.0 |

No GPU was observed or used. No system-wide install, `sudo` or new dependency
installation was performed.

---

## 5. Checkpoint state observed

| Checkpoint | Size | SHA-256 at Phase 2 start |
|---|---:|---|
| `best_model.pth` | 16 MB | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` |
| `training/model.pth` | 36 KB | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` |

Both were clean versus Git at Phase 2 start and were not modified by Phase 2.
`best_model.pth` remains the compatible raw state dict; `training/model.pth`
remains an incompatible legacy file that must not be unsafely loaded.

---

## 6. Governance consequence

Because no authorised real data, consent record, licence acceptance or
annotation provenance is present, the Phase 2 acquisition registry marks every
external candidate `BLOCKED` and the consolidated research-readiness report is
`BLOCKED`.

Synthetic fixtures are `IMPLEMENTED AND TESTED` as software infrastructure, but
their `research_use.allowed` flag is `false`. They may never be used to report
accuracy, generalization or language-specific detection performance.

---

## 7. Evidence commands

```bash
find . -maxdepth 3 -type d \( -name data -o -name datasets -o -iname '*faceforensics*' -o -iname '*celeb*' -o -iname '*dfdc*' -o -iname '*asvspoof*' -o -iname '*swecha*' \) -not -path './frontend-react/node_modules/*' -print
find examples/synthetic_files -maxdepth 1 -type f -printf '%f %s bytes\n' | sort
find . -type f \( -name '*.mp4' -o -name '*.wav' -o -name '*.flac' \) -not -path './frontend-react/node_modules/*' -print
df -h .
du -sh . --exclude=.git --exclude=frontend-react/node_modules
git status --short --branch
```

The commands above were run read-only during Phase 2; their results are
summarized in this document.
