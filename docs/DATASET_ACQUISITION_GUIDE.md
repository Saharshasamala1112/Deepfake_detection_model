# IndicDeepGuard Phase 2 — Dataset Acquisition Guide

**Status: IMPLEMENTED AND TESTED** (registry, validator and guide).  
**Acquisition status: BLOCKED** for every external dataset until the user
personally completes access and licence review.

This guide records how to acquire real datasets **manually**. The repository
does not download data, accept terms, submit forms, bypass authentication or
upload private community data.

---

## 1. Governing rules

1. No dataset may be downloaded by an automated Phase 2 command.
2. No licence or terms may be accepted on the user's behalf.
3. `licence.accepted` is `false` for every registry entry.
4. `UNKNOWN`, `UNAVAILABLE` and `NOT_APPLICABLE` values must stay explicit; no
   label, identity, speaker, language, dialect or consent value is inferred.
5. A local copy is not enough: terms, provenance and annotation completeness
   must also be recorded.
6. Private Swecha/community data must never be uploaded to an external service.

---

## 2. Acquisition-readiness matrix

| Dataset | Modality | Verified source position | Access | Registry status |
|---|---|---|---|---|
| FaceForensics++ | image/video | Access form after approval; data Terms of Use; code MIT | `REQUEST_REQUIRED` | `BLOCKED` |
| Celeb-DF v2 | video/image | Google/Tencent form; Terms to Use via form | `REQUEST_REQUIRED` | `BLOCKED` |
| DFDC | video | Project/download page found; licence text **UNVERIFIED** | `PLATFORM_OR_REQUEST_REQUIRED` | `BLOCKED` |
| DeeperForensics-1.0 | video/image | Public for non-commercial research; dataset Terms of Use | `PUBLIC_DOWNLOAD_TERMS_REQUIRED` | `BLOCKED` |
| WildDeepfake | image/video | Agreement form and access controls found; authoritative licence **UNVERIFIED** | `AGREEMENT_REQUIRED` | `BLOCKED` |
| ForgeryNet | image/video | Non-commercial research/educational restriction in official README | `PUBLIC_DOWNLOAD_TERMS_REQUIRED` | `BLOCKED` |
| ASVspoof 2019 | audio | Registration required; Edinburgh DataShare DOI | `REGISTRATION_REQUIRED` | `BLOCKED` |
| ASVspoof 2021 | audio | Official page states Open Data Commons Attribution Licence; Zenodo subsets | `PUBLIC_DOWNLOAD` | `BLOCKED` |
| WaveFake | audio | Zenodo record states CC BY-SA 4.0; reference corpora not redistributed | `PUBLIC_DOWNLOAD` | `BLOCKED` |
| FakeAVCeleb | multimodal | Request form; data request terms; code MIT | `REQUEST_REQUIRED` | `BLOCKED` |
| LAV-DF | multimodal | CC BY-NC 4.0; terms and conditions required | `TERMS_REQUIRED` | `BLOCKED` |
| Swecha Corpus | audio/video | Organisation site verified; corpus licence/consent **UNVERIFIED** | `DATA_OWNER_APPROVAL_REQUIRED` | `BLOCKED` |
| Telugu speech resources | audio | No specific resource or licence verified | `SOURCE_SELECTION_REQUIRED` | `BLOCKED` |

`BLOCKED` means no local copy, no user-performed acceptance and no complete
provenance/annotation set is present. It does **not** assert that a dataset can
never be used.

---

## 3. Authoritative sources read

| Dataset | URL | Verification level | What was read |
|---|---|---|---|
| FaceForensics++ | https://github.com/ondyari/FaceForensics | Authoritative repository README | Access form, Terms of Use link, MIT code licence |
| Celeb-DF v2 | https://github.com/danmohaha/celeb-deepfakeforensics | Authoritative repository README | Request forms, Terms to Use link, folder layout |
| DFDC | https://ai.meta.com/datasets/dfdc/ | Authoritative project page | Dataset description/download link; no licence text verified |
| DeeperForensics-1.0 | https://github.com/EndlessSora/DeeperForensics-1.0 | Authoritative repository README | Non-commercial research availability, Terms of Use PDF |
| ForgeryNet | https://github.com/yinanhe/ForgeryNet | Authoritative repository README | Non-commercial research/educational restriction |
| ASVspoof 2019 | https://www.asvspoof.org/index2019.html | Authoritative challenge page | Registration procedure, DOI, LA/PA tracks |
| ASVspoof 2021 | https://www.asvspoof.org/index2021.html | Authoritative challenge page | ODC Attribution Licence, Zenodo subset links |
| WaveFake | https://zenodo.org/records/5642694 | Authoritative data repository | CC BY-SA 4.0, 28.9 GB record, reference data not redistributed |
| FakeAVCeleb | https://github.com/DASH-Lab/FakeAVCeleb | Authoritative repository README | Request form, data terms, MIT code licence |
| LAV-DF | https://github.com/ControlNet/LAV-DF | Authoritative repository README | CC BY-NC 4.0, terms and conditions, download links |
| Swecha | https://swecha.org/ | Authoritative organisation site | Organisation description; no corpus-level terms found |
| WildDeepfake | https://github.com/opentai/wild-deepfake | Secondary repository | Agreement form/Hugging Face link; **not treated as authoritative licence proof** |

Where verification is `UNVERIFIED`, the registry intentionally does not assert
licence terms. The user must read the actual terms before any download.

---

## 4. Manual workflow for every external dataset

### Step 1 — Verify terms personally

Open the official source in the registry, read the exact current terms and
decide whether the intended research use is permitted. Record the licence/terms
identifier and version in your own notes. Do not let an automated tool click or
accept anything.

### Step 2 — Complete access manually

Use the official form, repository, Zenodo record or challenge registration
route. Credentials, if required, remain under the user's control. Never place
credentials in the repository.

### Step 3 — Download locally

Download only to a local path outside Git tracking (for example, a directory
excluded by `.gitignore`). Do not upload community or licensed data to external
services.

### Step 4 — Preserve annotation provenance

Use only labels, manipulation types, source IDs, speaker/identity tokens and
split assignments supplied by the dataset. For frame extraction, carry the
source video ID into `metadata.source_video_id`. Do not infer values from
filenames or visual content.

### Step 5 — Build a versioned manifest

Use the generic folder adapter with an explicit annotation JSON/JSONL when the
local layout supports it:

```bash
python -m data_engineering.cli discover \
  --adapter generic_local_folder \
  --root /path/to/authorised/dataset \
  --dataset-source DATASET_ID_FROM_REGISTRY \
  --modality image \
  --annotation-path /path/to/explicit_annotations.jsonl \
  --output-manifest /path/to/candidate_manifest.jsonl \
  --force
```

Set `license`, `consent_status`, `identity_id`/`speaker_id`, `language`,
`dialect`, `split_group` and `original_source_id` from supplied records. The
adapter leaves unspecified values as explicit sentinels.

### Step 6 — Validate governance

```bash
python -m data_engineering.cli governance \
  --manifest /path/to/candidate_manifest.jsonl \
  --base-dir /path/to/authorised/dataset \
  --json-report /path/to/governance_report.json \
  --force
```

If any sample is `rejected`, `licence_review` or `consent_review`, fix the source
metadata or remove that sample. The tool never repairs metadata automatically.

### Step 7 — Update registry local availability

After authorised local data and metadata are actually present, update the
matching entry in `data_engineering/dataset_registry.json`:

- `local_availability.status`: `PRESENT`
- `local_availability.paths`: actual local roots
- `licence.accepted`: `true` **only if the user personally accepted it**
- `blocking_reason`: `null` only when no blocker remains

Changing the registry is a manual, documented action requiring evidence.

---

## 5. Dataset-specific notes

### FaceForensics++

Use the official access form. Preserve original versus manipulated sequences,
manipulation method, identity/source-video ID and the exact Terms of Use
version. Visual splits should use `identity` or `source_video`.

### Celeb-DF v2

Use the official request form. Preserve `Celeb-real`, `YouTube-real` and
`Celeb-synthesis` provenance and the source video ID. Visual splits should use
`identity` or `source_video`.

### DFDC

Licence text was not verified from the fetched official page. Read the terms at
the actual download destination before proceeding. Use official
`metadata.json`/`train.csv` labels only; never infer labels from filenames.

### DeeperForensics-1.0

The official README states non-commercial research availability. Confirm that
the intended use qualifies, read the Terms of Use PDF and preserve identity and
source-video annotations.

### WildDeepfake

The authoritative source and licence were not fully verified. The available
repository references an agreement form and access controls. Verify the
authoritative source first; do not infer manipulation type from internet-video
filenames.

### ForgeryNet

Official README restricts use to non-commercial research and educational
purposes. Use official annotations for manipulation type, localization and
split membership.

### ASVspoof 2019 / 2021

Use protocol files for labels, spoofing type and speaker IDs. For 2019,
registration and credentials are required; for 2021, official Zenodo links and
the stated ODC Attribution Licence apply. Audio experiments are protocol-only
until an audio model exists; this repository does not claim audio detection.

### WaveFake

Zenodo states CC BY-SA 4.0. Attribution/share-alike obligations apply. Source
speaker metadata is not redistributed by the dataset record and must be supplied
explicitly if speaker-disjoint splits are required.

### FakeAVCeleb / LAV-DF

Both are multimodal candidates, not enabled models. Preserve paired audio and
video provenance separately. `metadata.audio_path`, `metadata.video_path` and
`metadata.av_pair_id` are required for pair-integrity verification. LAV-DF is
CC BY-NC 4.0; non-commercial terms must be respected.

### Swecha and Telugu speech resources

See `docs/SWECHA_DATA_GOVERNANCE.md` and
`docs/RESEARCH_EVALUATION_PROTOCOL.md`. No Swecha contact was made and no
Telugu speech dataset was selected or licence-verified.

---

## 6. Registry commands

```bash
python -m data_engineering.cli registry
python -m data_engineering.cli registry --dataset faceforensics++
python -m data_engineering.cli registry --dataset swecha-corpus
```

These commands only display registry data. They perform no network access.
