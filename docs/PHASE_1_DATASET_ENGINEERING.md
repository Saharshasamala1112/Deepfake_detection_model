# IndicDeepGuard Phase 1 — Research-Grade Dataset Engineering

Phase 1 adds a dataset foundation without changing the Phase 0 model, API or
frontend. It is implemented in the stdlib-only `data_engineering/` package.

No dataset was downloaded. No research metrics are reported here. No audio or
video model architecture was added.

---

## 1. Manifest schema

Format: UTF-8 JSON Lines (`.jsonl`), one JSON object per sample, version
`1.0`. Every record must contain exactly these top-level fields; custom values
belong in `metadata`.

| Field | Type | Requirement |
|---|---|---|
| `schema_version` | string | Must be `"1.0"` |
| `sample_id` | opaque token | Unique, e.g. `SYN_001` |
| `file_path` | string | Relative to a supplied `--base-dir` or manifest directory |
| `modality` | enum | `image`, `video`, `audio`, `document`, `multimodal` |
| `label` | enum | `real`, `fake`, `UNKNOWN` |
| `manipulation_type` | string | `NOT_APPLICABLE` for real; explicit value or `UNKNOWN` for fake |
| `dataset_source` | string | Explicit source name; never blank/guessed |
| `original_source_id` | opaque token or sentinel | Source-provided identifier |
| `identity_id` | opaque token or sentinel | For identity-disjoint visual splits |
| `speaker_id` | opaque token or sentinel | For speaker-disjoint speech splits |
| `language` | lowercase code or sentinel | e.g. `te`, `en` |
| `dialect` | string or sentinel | Preserve when available |
| `license` | string or sentinel | Explicit licence/terms |
| `consent_status` | enum | `CONSENTED`, `NOT_CONSENTED`, `PENDING`, `NOT_APPLICABLE`, `UNKNOWN`, `UNAVAILABLE` |
| `collection_source` | string or sentinel | Explicit collection provenance |
| `split_group` | opaque token or sentinel | Pre-assigned leakage group |
| `file_hash` | lowercase SHA-256 or sentinel | Computed from file bytes for duplicate detection |
| `metadata` | JSON object | Extra explicit metadata; no raw PII keys |

Explicit sentinels:

- `UNKNOWN`: value was not supplied.
- `UNAVAILABLE`: source does not provide the value.
- `NOT_APPLICABLE`: concept does not apply.

Validation is strict:

- Missing/extra top-level fields are rejected.
- `sample_id` must be unique.
- `file_hash` must be a valid SHA-256 or sentinel.
- `identity_id` and `speaker_id` must be opaque tokens, not raw names or contact details.
- `metadata` keys such as `full_name`, `email`, `phone`, `address`, `password`, `token` and `secret` are rejected.
- Contradictory label/manipulation combinations are rejected.
- `UNKNOWN` labels are allowed in a manifest but blocked from training/evaluation splits.

The implementation never infers manipulation labels, consent, speaker identity
or language from filenames, folder names, audio content or image content.

---

## 2. Adapter architecture

`DatasetAdapter` requires:

- `detect(root)` — decide whether a usable local dataset exists.
- `discover(root, ...)` — read structure, validate files, compute hashes and
  emit normalized records.

### Implemented adapter

`generic_local_folder` reads the existing Phase 0 convention:

```text
root/
├── real/
└── fake/
```

Folder names are treated as existing labels, not content-derived labels.
Everything else defaults to explicit sentinels unless supplied through an
optional JSON/JSONL annotation file. The adapter reports missing metadata,
unsupported formats, unmatched annotation entries and files it could not hash.

### Documented extension interfaces

The following adapters are registered as `BLOCKED_NOT_AVAILABLE`; they return
a structured blocked result with expected layout and required metadata, and
never produce synthetic records:

| Dataset | Modality | Interface notes |
|---|---|---|
| FaceForensics++ | image/video | Preserve method, identity and source video |
| Celeb-DF | video/image | Preserve identity and source video |
| DFDC | video | Use official metadata for labels |
| DeeperForensics | video/image | Requires identity/source annotations |
| WildDeepfake | image/video | No filename-based manipulation inference |
| ForgeryNet | image/video | Requires official annotation files |
| ASVspoof | audio | Protocol files provide labels and speaker IDs |
| WaveFake | audio | Vocoder metadata provides manipulation type |
| FakeAVCeleb | multimodal | Preserve video and audio provenance separately |
| LAV-DF | multimodal | Requires local annotation JSON |
| Swecha | audio/video | Explicit consent, licence, language and dialect required |

To add an available adapter, subclass `DatasetAdapter`, register it in
`ADAPTER_REGISTRY`, and add synthetic-fixture tests. Do not download data in
the adapter.

---

## 3. Split generation and leakage prevention

CLI:

```bash
python -m data_engineering.cli split \
  --manifest examples/synthetic_manifest.jsonl \
  --output-dir /tmp/indicdeepguard_splits \
  --group-policy identity \
  --ratios 0.7 0.15 0.15 \
  --seed 42
```

Supported group policies:

- `identity` — identity-disjoint, using `identity_id`.
- `speaker` — speaker-disjoint, using `speaker_id`.
- `source_video` — source-video-disjoint, using `metadata.source_video_id`,
  `source_video`, `video_id`, then explicit `original_source_id`.
- `split_group` — uses the manifest's pre-assigned `split_group`.
- `none` — sample-level splitting; explicitly warned as not leakage-safe.

Safety behavior:

- Missing required group metadata blocks the split unless
  `--allow-unknown-groups` is explicitly supplied.
- Missing file hashes block the split.
- Duplicate hashes are grouped into one indivisible unit across splits.
- Assignments are deterministic for a fixed seed and input order.
- Any identity, speaker, source-video, split-group or hash overlap across the
  generated splits is reported and, for the enforced policy, treated as an error.
- `UNKNOWN` labels block splitting.
- Class distribution is written into `split_report.json`.

Outputs:

```text
train_manifest.jsonl
val_manifest.jsonl
test_manifest.jsonl
split_report.json
```

Existing output files are protected unless `--force` is supplied.

---

## 4. Audit reports

CLI:

```bash
python -m data_engineering.cli audit \
  --manifest examples/synthetic_manifest.jsonl \
  --json-report /tmp/audit.json \
  --markdown-report /tmp/audit.md \
  --force
```

Reports include:

- total and schema-valid records
- real/fake/`UNKNOWN` distribution
- modality, dataset source and language distributions
- missing files and hash mismatches
- duplicate hashes
- missing labels, provenance, licence and consent
- `NOT_CONSENTED` samples
- unsupported formats
- split overlap warnings
- schema issues

Reports contain pseudonymous tokens only and exclude raw names, phone
numbers, emails and addresses.

---

## 5. Connection to Phase 0

The original folder loader remains unchanged:

```python
DeepfakeDataset("data/train")
```

A manifest loader is now available:

```python
ManifestImageDataset(records, base_dir=..., verify_hash=True)
```

`train.py` and `evaluate.py` retain their original flags and add optional:

```bash
python train.py \
  --train-manifest /tmp/indicdeepguard_splits/train_manifest.jsonl \
  --val-manifest /tmp/indicdeepguard_splits/val_manifest.jsonl \
  --manifest-base-dir /path/to/dataset/root

python evaluate.py \
  --test-manifest /tmp/indicdeepguard_splits/test_manifest.jsonl \
  --manifest-base-dir /path/to/dataset/root
```

No model architecture, optimizer, threshold or inference scoring logic was
changed. The checkpoint loader and safety rules from Phase 0 remain in force.

---

## 6. Swecha and Telugu protocol

Swecha community contributions are handled with an explicit policy module:

- Authentic recordings are `real` with `manipulation_type=NOT_APPLICABLE`;
  they are never labelled fake automatically.
- A fake label requires explicit
  `metadata.swecha_manipulation_label=ANNOTATED_FAKE` and a non-sentinel
  manipulation type.
- `synthetic_voice_clone`, `generated_from_community_identity` and
  `voice_conversion` flags block a record.
- `consent_status=CONSENTED` is required for Swecha community data.
- Telugu (`te`) and dialect metadata are preserved where supplied; missing
  values are reported, not guessed.
- Reports keep opaque identity/speaker tokens and no raw PII.

Build a separate Telugu evaluation plan:

```bash
python -m data_engineering.cli telugu-eval \
  --manifest /path/to/swecha_manifest.jsonl \
  --split-dir /tmp/indicdeepguard_splits \
  --output /tmp/telugu_protocol.json
```

The protocol builder returns `metrics: null`. It does not train or evaluate a
model and does not mix Telugu results into other-language claims.

---

## 7. Example and tests

`examples/synthetic_manifest.jsonl` plus `examples/synthetic_files/` contain
12 flat-colour synthetic software-test fixtures with explicit identity, source
and group tokens. They are not deepfake samples and not research data.

```bash
python -m pytest -q
```

Phase 1 suites cover schema validation, invalid records, missing files,
duplicates, group-aware splits, identity/speaker/source leakage,
reproducibility, class distributions, adapters, audit reports, manifest
loading, Swecha safeguards and the Telugu protocol. All fixtures are
synthetic and local.

---

## 8. Integration readiness and blockers

### Ready as interfaces, not yet populated

All named datasets above have documented adapter contracts. None is present in
this checkout, so none currently produces records.

### Blockers

| Dataset/capability | Blocker |
|---|---|
| FaceForensics++, Celeb-DF, DFDC, DeeperForensics, ForgeryNet | Access approval and local copies not available |
| WildDeepfake, FakeAVCeleb, LAV-DF | Local copies and official annotations not available |
| ASVspoof, WaveFake | Local audio and protocol/vocoder metadata not available |
| Swecha | Access, licence, consent, language/dialect and explicit labels must be supplied by the data owner |
| Identity/speaker/source splits | Opaque group metadata must exist in source annotations |
| Research evaluation | No real labelled, consented dataset is present |

Until these blockers are resolved, all adapter outputs for these datasets stay
BLOCKED and no research performance claim should be made.
