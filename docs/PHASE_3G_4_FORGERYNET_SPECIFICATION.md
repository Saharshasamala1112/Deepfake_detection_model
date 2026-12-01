# Phase 3G.4 — ForgeryNet Specification and Boundary

**Verification date:** 2026-12-01  
**Scope:** read-only review of four official ForgeryNet sources and conservative integration-readiness design. No dataset download, terms acceptance, access request, training or evaluation.

This document separates **official-source facts**, **verified local facts** and **unverified assumptions**. A successful software test is not research evidence. `PRESENT_RESEARCH_ELIGIBLE` is only an integration-readiness state: it means a caller-supplied local root has the documented layout, its caller-supplied checksum file verifies, and the registry does not block research use. It is not a licence finding, consent finding or training approval.

---

## 1. Official sources reviewed

| Source | URL | Status | What was used |
|---|---|---|---|
| Official project page | `https://yinanhe.github.io/projects/forgerynet` | IMPLEMENTED AND TESTED | Dataset scale, task descriptions, download section, published checksums |
| Official GitHub repository | `https://github.com/yinanhe/ForgeryNet` | IMPLEMENTED AND TESTED | README use restriction, `Readme.txt` layout and list-file formats |
| Paper | `https://arxiv.org/abs/2103.05630` | IMPLEMENTED AND TESTED | Original-source description, split construction and stated limitations |
| OpenDataLab catalogue | `https://opendatalab.com/OpenDataLab/ForgeryNet` | BLOCKED | Catalogue existence only; page content could not be read in this environment |

No other source was used to make a dataset claim. The catalogue page did not provide readable mirror, licence or access conditions, so none are asserted from it.

---

## 2. Official-source facts, without inference

### 2.1 Scale and tasks

- The official project page reports **2.9 million images** and **221,247 videos** across its tasks.
- The project describes image-level forgery detection, video-level forgery detection, spatial localization and temporal localization.
- The README abstract reports **7 image-level** forgery approaches; its n-way description names real plus **15 image-level** forgery approaches. Both statements are recorded, and the conflict is not resolved by inference.
- The repository reports **8 video-level** forgery approaches.
- The public list files carry binary, triple and 16-class labels. Exact class semantics are **not** inferred by this tooling; each sample's labels must be supplied explicitly and cross-checked against the named official line.

### 2.2 Files and annotations

- `Readme.txt` documents `Train/images`, `Train/videos` and `Train/spatial_localize`.
- Image list lines follow `<image_name> <binary_cls_label> <triple_cls_label> <16cls_label>`.
- Video list lines follow `<segmentation length> <video_name> [segmentation info]* <binary_cls_label> <triple_cls_label> <16cls_label>`.
- Spatial masks and temporal segments are documented by the project. This phase maps only the image and video media needed by the existing visual contracts; localization annotations were not implemented.

### 2.3 Access and use

- Training, validation and public test archives are linked from the official project page.
- The official repository README restricts software use to **non-commercial research and educational purposes**.
- No repository-root `LICENSE` file for the dataset was found. The README restriction is not treated as an accepted licence, a per-file licence, consent or permission to train.
- No click-through acceptance form, account requirement or access-request flow is documented on the project page. This workflow performs none of those actions.
- The paper states that the original source datasets carry a Creative Commons Attribution licence. That statement is context only; it is not treated as ForgeryNet-wide licensing, per-file consent or authorization.

### 2.4 Split and identity limitations

- The paper describes an identity-based roughly **7:3** training/evaluation split.
- AVSpeech lacks identity annotations, and the paper notes that validation and test identities may overlap.
- Therefore, identity-disjointness is **not** assumed. A caller must supply explicit opaque identity/source-group metadata and a protected split before any research use.

---

## 3. Source conflicts and documented limitations

| Item | Status | Conservative treatment |
|---|---|---|
| Project-page and `Readme.txt` checksum values differ | BLOCKED | No checksum is hardcoded; integrity comes only from a caller-supplied manifest for the specific local copy. |
| 7 versus 15 image-level approach descriptions | BLOCKED | Exact label vocabulary is not inferred; explicit owner annotations must match the named official line. |
| Original-source CC-BY statement | BLOCKED | Not applied as per-file consent, ForgeryNet licence or training permission. |
| Absence of a dataset-root licence file | BLOCKED | Registry entry stays `BLOCKED`; owner-recorded permitted use is still required. |
| No per-file identity/consent/provenance annotation documented | BLOCKED | All such values must be supplied explicitly by the data owner. |
| OpenDataLab page unreadable here | BLOCKED | No mirror claim is made. |
| Official list files not redistributed in this checkout | BLOCKED | Caller must supply the authoritative list files with the local copy. |

---

## 4. Local facts verified in this checkout

| Item | Status | Observation |
|---|---|---|
| `INDICDEEPGUARD_FORGERYNET_ROOT` | BLOCKED | Unset at verification time. |
| Documented candidate roots | BLOCKED | `data`, `datasets`, `dataset`, `ForgeryNet`, `forgerynet` and the immediate parent `data` location are absent. |
| Registry local paths | BLOCKED | The `forgerynet` entry has no registered local path. |
| Real ForgeryNet media or list files | BLOCKED | None were present, opened or hashed as real research data. |
| Discovery result without a root | IMPLEMENTED AND TESTED | `NOT_CONFIGURED`. |
| Discovery result with a nonexistent explicit root | IMPLEMENTED AND TESTED | `NOT_PRESENT`. |
| Registry status | IMPLEMENTED AND TESTED | The existing `forgerynet` entry remains `BLOCKED`, with `licence.accepted: false` and local availability `NOT_PRESENT`. |

---

## 5. Discovery state machine

| State | Meaning | Research status |
|---|---|---|
| `NOT_CONFIGURED` | No explicit root, environment variable or registry path was supplied. | BLOCKED |
| `NOT_PRESENT` | Configured paths were examined and none exists. | BLOCKED |
| `PRESENT_INTEGRITY_BLOCKED` | A path exists but layout, checksums or checksum evidence are missing or invalid. | BLOCKED |
| `PRESENT_GOVERNANCE_BLOCKED` | Layout and checksums verify, but registry/governance evidence blocks research use. | BLOCKED |
| `PRESENT_RESEARCH_ELIGIBLE` | Layout and caller-supplied checksums verify and the registry does not block research use. Scoped authorization is still required. | BLOCKED |
| `ACCESS_PENDING` | Caller-supplied access evidence says access is pending. | BLOCKED |
| `ACCESS_DENIED` | Caller-supplied access evidence says access is denied. | BLOCKED |

Discovery scope is limited to the explicit `--root` argument, `INDICDEEPGUARD_FORGERYNET_ROOT` and paths recorded in the existing registry. No broad filesystem search is performed.

---

## 6. What was added, and what was deliberately omitted

| Item | Status | Detail |
|---|---|---|
| Read-only ForgeryNet adapter | IMPLEMENTED AND TESTED | Strict layout, integrity, official-line and explicit-metadata checks; produces candidate records only. |
| Onboarding orchestration | IMPLEMENTED AND TESTED | Reuses manifest `1.0`, registry/governance `2.0`, group-aware splitting and the existing gates. |
| Three machine-readable CLI commands | IMPLEMENTED AND TESTED | `forgerynet-discover`, `forgerynet-audit`, `forgerynet-readiness`. |
| Additive registry facts | IMPLEMENTED AND TESTED | Four official sources and the caller-checksum manual step were recorded; status remains `BLOCKED`. |
| Dedicated frame extraction command | NOT IMPLEMENTED | No authorized local video was supplied; existing frame tooling is not duplicated. |
| Dedicated split command | NOT IMPLEMENTED | Existing group-aware split tooling is reused only with caller-supplied split metadata. |
| Real-data integration | BLOCKED | No authorized copy, accepted terms, provenance/consent package, protected split or scoped approval exists. |
| Training, fine-tuning or benchmarking | NOT IMPLEMENTED | No optimizer step, metric, checkpoint write or held-out result was produced. |

No model contract was changed: `efficientnet_b0_v1` and `xception_v1`, one-logit `(B, 1)` output, higher logit means `FAKE`, no pretrained downloads, explicit local checkpoints and `build_image_model("xception_style")` refusal are preserved by the full regression suite.
