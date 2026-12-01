# Phase 3G.2A — DFDC Preview Specification and Boundary

**Status:** readiness tooling implemented; real DFDC Preview research remains `BLOCKED`.  
**Sources consulted:** Meta's DFDC dataset page and arXiv:1910.08854 only. No other dataset source was used.  
**Verified on:** 2026-11-29.

This document records what the two authoritative sources say, what the adapter assumes as a local-file convention, and what remains unverified. It deliberately does not treat DFDC Preview as interchangeable with the full DFDC competition dataset.

---

## 1. Authoritative sources

| ID | Source URL | Use |
|---|---|---|
| S1 | `https://ai.meta.com/datasets/dfdc/` | Official project page; dataset versions, access prerequisites and actor agreement statements. |
| S2 | `https://arxiv.org/abs/1910.08854` | Official Preview paper, `arXiv:1910.08854v2`; construction, metadata, filename and clip-count statements. |

Only these two URLs were used as authoritative dataset sources. No external summary, mirror, repository, forum or dataset download was used.

---

## 2. Verified official facts

Every statement below is marked `VERIFIED_OFFICIAL`.

| # | Fact | Source |
|---|---|---|
| V1 | The Meta page is dated `JUNE 25, 2020` and is titled `Deepfake Detection Challenge Dataset`. | S1 |
| V2 | DFDC has two documented versions: a **Preview dataset** of `5k videos` with `two facial modification algorithms`, and a **Full dataset** of `124k videos` with `eight facial modification algorithms`. | S1 |
| V3 | The full dataset was used by participants in a Kaggle competition. The preview is a separate release with its own associated paper. | S1, S2 |
| V4 | The dataset was created with paid actors who entered into an agreement to the use and manipulation of their likenesses. | S1, S2 |
| V5 | Access prerequisites include an AWS account with IAM user and access keys, plus an AWS account ID. | S1 |
| V6 | The Preview paper was submitted `19 Oct 2019` and revised `23 Oct 2019`; its abstract describes `5K videos` and two facial modification algorithms. | S2 |
| V7 | The paper states that no publicly available data or data from social media sites was used to create the Preview dataset. | S2 |
| V8 | A set of `66` actors was chosen from the crowdsourced pool and split into training and testing sets to avoid cross-set face swaps. | S2 |
| V9 | The two methods are named `method_A` and `method_B`. Their algorithms were not disclosed to participants. | S2 |
| V10 | In the paper's terminology, the base video identity is the **target** and the face swapped onto it is the **swapped** identity. All base and target videos are provided in the training corpus. | S2 |
| V11 | `dataset.json`, located at the dataset root, lists swapped and target identities, train/test assignment and augmentations for every video. | S2 |
| V12 | Swapped video filenames carry the swapped ID, target ID, target-video ID and clip ID, in that order. | S2 |
| V13 | Documented test augmentations are FPS reduced to 15, resolution reduced to one quarter, and reduced encoding quality; no video receives more than one augmentation. | S2 |
| V14 | The paper reports `4,464` unique training clips and `780` unique test clips after clipping and augmentation. Its comparison table lists `5,214` Preview videos and actor consent as `Y`. | S2 |
| V15 | Official results tables are historical paper baselines; they are not results of this repository and are not used as project evidence. | S2 |

---

## 3. Preview versus full DFDC

| Property | DFDC Preview | Full DFDC | Project decision |
|---|---|---|---|
| Video count | `5k` on the Meta page; `5,214` in the paper's table | `124k` on the Meta page | Only Preview is in scope for Phase 3G.2A. |
| Facial modification algorithms | `2`, named `method_A` and `method_B`, algorithms undisclosed | `8` | No method list is transferred between releases. |
| Associated paper | arXiv:1910.08854 | Separate 2020 paper linked from the Meta page | Only the Preview paper is authoritative here. |
| Competition use | Not the dataset used in the Kaggle competition | Used in the Kaggle competition | Competition access or results are not assumed. |
| Adapter identity | `dfdc-preview` / `dfdc_preview` | No full-DFDC adapter in this phase | The pre-existing `dfdc` registry stub remains a separate `BLOCKED` entry. |

---

## 4. Adapter assumptions and local conventions

These are `ASSUMPTION` items chosen by this implementation. They are not claims that the official release necessarily uses these exact values in every local copy.

| # | Assumption / convention | Rationale |
|---|---|---|
| A1 | A recognized root has a root-level `dataset.json` object containing exactly `train` and `test` objects keyed by video reference. | Matches V11's root-level metadata and train/test assignment. Unknown keys and layouts are rejected. |
| A2 | Each video entry supplies explicit label `REAL`/`FAKE`, method `METHOD_A`/`METHOD_B`/`NOT_APPLICABLE`, target and swapped identity IDs, target-video ID, clip ID, split assignment and optional augmentation. | Implements V9–V12 without inferring values from filenames. |
| A3 | `NOT_APPLICABLE` is valid for a real video's method and swapped identity, and for videos without augmentation. | It is an explicit sentinel, not an inferred label or identity. |
| A4 | Supported augmentation tokens are `NOT_APPLICABLE`, `NONE`, `FPS_15`, `RESOLUTION_QUARTER` and `ENCODING_QUALITY`. | Maps V13 conservatively; unsupported or unknown values are rejected. |
| A5 | Owner-supplied per-file annotations are required for licence, consent, collection source, dataset version, provenance and split grouping. | V4 and V11 do not establish the rights of a specific local copy. |
| A6 | Manifest records use `dataset_source=dfdc_preview`, schema `1.0`, opaque sample IDs and original SHA-256 hashes. | Preserves existing repository contracts and traceability. |
| A7 | Source-video grouping prefers the explicit `source_video_id`/`target_video_id` relationship; identity tokens are also preserved. | Prevents original/manipulated pairs and related identities from crossing splits. |

No assumption is used to invent labels, identities, consent, licence, provenance or permission. Missing values remain missing and produce actionable errors.

---

## 5. Explicitly not verified and blocked

| Item | Status | Reason |
|---|---|---|
| Local DFDC Preview copy | `BLOCKED` | `INDICDEEPGUARD_DFDC_PREVIEW_ROOT` was unset; explicit repository and parent-directory candidates were absent. |
| Licence and terms text for the local copy | `BLOCKED` | Terms must be read and recorded personally by the data owner. The adapter does not accept terms. |
| Permitted-use scope | `BLOCKED` | Not supplied as owner evidence for a specific local copy. |
| Consent evidence for each actor in a local copy | `BLOCKED` | V4 is a paper/page fact, not a verified consent package for a local copy. |
| Provenance and authoritative annotations | `BLOCKED` | No owner-supplied annotation or provenance package was supplied. |
| Leakage-safe protected split | `BLOCKED` | No reviewed group-disjoint split reference exists for real data. |
| Scoped `TrainingAuthorization` | `BLOCKED` | No written scoped authorization was supplied; this workflow never creates one. |
| Full DFDC dataset access | `BLOCKED` | Out of scope and not assumed from Preview facts. |
| ForgeryNet | `BLOCKED` | A separate future dataset; no DFDC metadata or identity is transferred to it. |

Synthetic videos in tests are software fixtures only. They are never counted as DFDC Preview samples or research evidence.

---

## 6. Claims this specification does not make

- No claim that DFDC Preview data are present locally.
- No claim that the project has permission to train on any DFDC data.
- No claim that actor consent in the paper constitutes a locally verifiable consent record.
- No accuracy, generalization, robustness or Indic-language result.
- No equivalence between DFDC Preview and full DFDC, ForgeryNet or FaceForensics++.
- No model, checkpoint, optimizer step or held-out evaluation result.

See [`docs/PHASE_3G_2A_ONBOARDING_GUIDE.md`](PHASE_3G_2A_ONBOARDING_GUIDE.md) for the required user inputs and [`docs/PHASE_3G_2A_GOVERNANCE_AUDIT.md`](PHASE_3G_2A_GOVERNANCE_AUDIT.md) for the gate evidence mapping.
