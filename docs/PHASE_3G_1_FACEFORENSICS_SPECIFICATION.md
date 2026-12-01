# Phase 3G.1 — FaceForensics++ Specification Review

**Phase:** 3G.1, first authorized FaceForensics++ onboarding preparation  
**Verification date:** 2026-11-29  
**Scope:** specification research and read-only tooling contract. This document does **not** accept terms, request access, download data, claim a licence, or authorize training.

---

## 1. Evidence boundary

This document separates what was verified from authoritative project material from implementation assumptions made by IndicDeepGuard. No statement here grants permission to use FaceForensics++ data.

| Evidence class | Meaning | Used for |
|---|---|---|
| `VERIFIED_OFFICIAL` | Directly stated in the official repository README, official dataset README or official benchmark landing page during this phase. | Layout names, method names, published counts and access process. |
| `VERIFIED_LOCAL` | Directly observed in this checkout or its existing registry. | Current repository state, existing manifest schema, existing gates and absent dataset. |
| `ASSUMPTION` | IndicDeepGuard tooling convention chosen to preserve governance. It is **not** an official dataset statement. | Annotation file shape, opaque IDs, sentinel usage and split policy. |
| `NOT VERIFIED` | Not established by available authoritative material. | Consent per identity, licence acceptance, ownership of a local copy, scientific label correctness. |

---

## 2. Authoritative sources consulted

| Source | URL | Verification level | Claims used |
|---|---|---|---|
| Official FaceForensics++ repository README | <https://github.com/ondyari/FaceForensics> | `VERIFIED_OFFICIAL` | Dataset size, manipulation methods, access workflow, terms/code licence separation, benchmark link. |
| Official dataset directory README | <https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md> | `VERIFIED_OFFICIAL` | Directory structure, compression levels, split counts, `conversion_dict.json`, filename pairing convention. |
| Official benchmark landing page | <https://kaldir.vc.in.tum.de/faceforensics_benchmark/> | `VERIFIED_OFFICIAL` | Existence of the automated compression benchmark. No benchmark image was downloaded or used. |
| Existing acquisition registry | [`data_engineering/dataset_registry.json`](../data_engineering/dataset_registry.json) | `VERIFIED_LOCAL` | FaceForensics++ entry is `BLOCKED`, terms not accepted, local availability `NOT_PRESENT`. |
| Existing manifest schema | [`data_engineering/manifest.py`](../data_engineering/manifest.py) | `VERIFIED_LOCAL` | Manifest schema `1.0`, fixed sentinels, strict field validation and SHA-256 requirement. |

No web search result, forum post, blog, third-party mirror or inferred filename convention was used as an authoritative source.

---

## 3. Verified official facts

### 3.1 Dataset scope

- `VERIFIED_OFFICIAL`: the dataset is described as **1000 original video sequences** manipulated with four automated methods: **Deepfakes, Face2Face, FaceSwap and NeuralTextures**.
- `VERIFIED_OFFICIAL`: the original sequences come from **977 YouTube videos** (repository README).
- `VERIFIED_OFFICIAL`: **FaceShifter** was added later and the official README points to its dataset page. This adapter recognizes the official method directory only when the local owner supplies it with explicit annotations; it does not infer rights or labels from the directory name.
- `VERIFIED_OFFICIAL`: binary manipulation masks are provided for several methods. Phase 3G.1 does **not** consume masks or claim localization performance.
- `VERIFIED_OFFICIAL`: an automated compression benchmark with 1000 images is described by the official README. Phase 3G.1 did not download or use any benchmark image.

### 3.2 Directory layout

`VERIFIED_OFFICIAL` layout tokens:

```text
<root>/downloaded_videos/
<root>/original_sequences/youtube/c0/
<root>/original_sequences/youtube/raw/
<root>/original_sequences/youtube/c23/
<root>/original_sequences/youtube/c40/
<root>/original_sequences/actors/...
<root>/manipulated_sequences/Deepfakes/...
<root>/manipulated_sequences/DeepFakeDetection/...
<root>/manipulated_sequences/Face2Face/...
<root>/manipulated_sequences/FaceSwap/...
<root>/manipulated_sequences/NeuralTextures/...
```

The official dataset README also documents `videos` / `masks` subdirectories and a `conversion_dict.json` that can map original sequence names back to YouTube IDs. Phase 3G.1 does **not** use `conversion_dict.json` to infer identity, consent or licence.

The adapter recognizes these compression levels: `raw`, `c0`, `c23`, `c40`. It recognizes these original sources: `youtube`, `actors`. It recognizes these manipulation method directory names (case-insensitively): `Deepfakes`, `DeepFakeDetection`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `FaceShifter`. Any other directory is rejected as an unknown layout; it is never guessed.

### 3.3 Filenames and relationships

- `VERIFIED_OFFICIAL`: manipulated filenames encode target and source sequence tokens.
- `ASSUMPTION`: the adapter parses the documented `<target>_<source>` form only to **cross-check** an owner-supplied annotation. The filename alone never becomes a label, identity, consent record or licence.
- `ASSUMPTION`: for DeepFakeDetection, the adapter recognizes the documented actor-style form `<target_actor>_<source_actor>__<sequence>__<experiment-id>` and stores opaque relationship metadata. It does not decode YouTube IDs or personal identities.
- `ASSUMPTION`: `source_video_id` in a Phase 3G.1 annotation is the explicit leakage group for an original video and all of its manipulated derivatives. This is a governance choice, not an official dataset field.

### 3.4 Published splits

- `VERIFIED_OFFICIAL`: the official dataset README describes **720 train**, **140 validation** and **140 test** videos.
- `NOT VERIFIED`: Phase 3G.1 has no official split file available locally and therefore does not reuse, reconstruct or claim those splits.
- `ASSUMPTION`: a local research split must be generated from explicit opaque groups with source-video derivatives kept together. The generated split is tooling evidence only until independently reviewed.

### 3.5 Access and terms

- `VERIFIED_OFFICIAL`: access requires a user-submitted form; a download script link is sent after approval.
- `VERIFIED_OFFICIAL`: data are released under the **FaceForensics Terms of Use** while the code is MIT licensed.
- `VERIFIED_OFFICIAL`: the terms link published by the project is <http://kaldir.vc.in.tum.de/faceforensics_tos.pdf>.
- `NOT VERIFIED`: no terms text was accepted, no permission was granted, and no user ownership of a local copy was verified in this phase.
- `VERIFIED_LOCAL`: the existing registry records `licence.accepted: false`, `local_availability.status: NOT_PRESENT` and overall `status: BLOCKED`.

---

## 4. Local discovery result

The following read-only discovery was performed on 2026-11-29:

| Check | Result |
|---|---|
| `INDICDEEPGUARD_FACEFORENSICS_ROOT` | unset |
| `./data`, `./datasets`, `./dataset`, `./FaceForensics++` | `MISSING` |
| `../data` | `MISSING` |
| JSONL manifests in scope | only `examples/synthetic_manifest.jsonl` |
| Eligible local real dataset | `NOT PRESENT` |

No unrestricted filesystem traversal was performed. No synthetic file was substituted for a real FaceForensics++ sample.

---

## 5. Adapter contract derived from the specification

The adapter lives at [`data_engineering/adapters/faceforensics.py`](../data_engineering/adapters/faceforensics.py) and is exposed through the unchanged `data_engineering.adapters` import surface.

### 5.1 Hard rules

1. Read only from an explicitly supplied root, `INDICDEEPGUARD_FACEFORENSICS_ROOT`, or paths already recorded in the registry. No filesystem-wide search.
2. Require both `original_sequences/` and `manipulated_sequences/` to identify a layout.
3. Reject unknown source directories, compression levels, method directories, media subdirectories and modalities.
4. Require one explicit annotation per media file. Labels, manipulation categories, `identity_id`, `original_source_id`, `source_video_id`, `split_group`, licence, consent status, collection source, dataset version and annotation provenance cannot be inferred from a path.
5. Use folder role and method name only to cross-check the explicit annotation. A mismatch rejects the sample.
6. Preserve original-to-manipulated relationships as opaque `target_sequence_id`, `source_sequence_id` and `source_video_id` metadata.
7. Compute SHA-256 from the original local file. Never modify the original file.
8. Emit only manifest schema `1.0` records with the existing strict validator.
9. Record owner-supplied authorization evidence as evidence only. The adapter never accepts terms, never verifies ownership and never grants research permission.

### 5.2 Required annotation fields

`label`, `manipulation_type`, `identity_id`, `original_source_id`, `source_video_id`, `split_group`, `license`, `consent_status`, `collection_source`, `dataset_version`, `annotation_provenance`, `target_sequence_id`.

`manipulation_type: NOT_APPLICABLE` and `consent_status: NOT_APPLICABLE` are valid explicit values for original samples under the existing manifest sentinel rules. All other required fields must be non-sentinel opaque tokens or explicit values permitted by the manifest schema.

---

## 6. Open items that remain BLOCKED

The following cannot be resolved by specification review:

- an approved local copy with a verified provenance chain;
- owner-supplied, recorded acceptance of the FaceForensics Terms of Use and permitted-use scope;
- authoritative per-file annotations with opaque identity, source-video and grouping metadata;
- consent evidence for any identity represented in the local copy;
- a reviewed, protected, group-disjoint split that keeps originals and derivatives together;
- an updated registry entry that is no longer `BLOCKED`;
- a scoped `TrainingAuthorization` matching a versioned `VisualExperimentConfig`;
- any EfficientNet/Xception benchmark or generalization result.

See [`docs/PHASE_3G_1_GOVERNANCE_AUDIT.md`](PHASE_3G_1_GOVERNANCE_AUDIT.md) and [`docs/PHASE_3G_1_IMPLEMENTATION_REPORT.md`](PHASE_3G_1_IMPLEMENTATION_REPORT.md).
