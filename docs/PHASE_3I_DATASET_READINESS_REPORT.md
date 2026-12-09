# Phase 3I — Dataset Readiness Report

**Status:** IMPLEMENTED AND TESTED for governance tooling; all real datasets BLOCKED  
**Date:** 2026-12-09

## 1. Purpose and Method

Record the current governance state of the datasets inspected by the existing repository tooling and what temporal-annotation evidence each still lacks. This report is derived from the repository's own registry and documentation only. **No external dataset was downloaded, inspected, modified or evaluated in this phase**, and no registry entry was changed.

A local file being present would not imply research authorization; in fact no dataset copy is present.

## 2. Summary

| Dataset | Registry status | Licence | Access | Local copy | Research eligibility |
|---|---|---|---|---|---|
| DFDC Preview | BLOCKED | UNVERIFIED | AWS account + IAM required | NOT PRESENT | BLOCKED |
| ForgeryNet | BLOCKED | VERIFIED SOURCE LINK | Public download + terms required | NOT PRESENT | BLOCKED (conditional research use only after terms and authorization) |
| FaceForensics++ | BLOCKED | VERIFIED SOURCE LINK | Request required | NOT PRESENT | BLOCKED (conditional research use only after terms and authorization) |
| Swecha/community corpus | BLOCKED | UNVERIFIED | Data-owner approval required | NOT PRESENT | BLOCKED |

## 3. Per-Dataset Findings

### 3.1 DFDC Preview (registry id `dfdc-preview`)

1. **Officially documented annotation format:** NOT VERIFIED in this checkout; official metadata must be confirmed from the official source before use.
2. **Available temporal granularity:** UNKNOWN; no local annotations were inspected.
3. **Known label definitions:** UNKNOWN here; the registry declares video modality only.
4. **Provenance requirements:** file checksum, file provenance, access approval, research purpose and authorization package per Phase 3I governance.
5. **Licence and access restrictions:** licence `UNVERIFIED`; access requires an AWS account and IAM credentials; registry `research_use.allowed = false` until authoritative terms, permitted-use scope, provenance/consent evidence and a verified local copy exist.
6. **Identity/source-video grouping availability:** recommended policy `source_video`; actual metadata UNVERIFIED.
7. **Local availability:** NOT PRESENT.
8. **Missing evidence:** accepted terms, verified local copy, checksum manifest, provenance/consent package, annotation authorization, temporal annotations.
9. **Research eligibility:** BLOCKED.

### 3.2 ForgeryNet (registry id `forgerynet`)

1. **Officially documented annotation format:** NOT VERIFIED in this checkout; must come from official annotations.
2. **Available temporal granularity:** UNKNOWN; not inspected.
3. **Known label definitions:** UNKNOWN here; official vocabulary required.
4. **Provenance requirements:** access evidence, authorization evidence, integrity inventory and checksums before any split or annotation.
5. **Licence and access restrictions:** licence `VERIFIED_SOURCE_LINK`; access requires public download and terms acceptance; registry research use is conditional on non-commercial research/education use and official annotations.
6. **Identity/source-video grouping availability:** recommended policy `source_video`; actual metadata UNVERIFIED.
7. **Local availability:** NOT PRESENT.
8. **Missing evidence:** terms acceptance, local copy, integrity manifest, provenance/consent package, owner-recorded authorization, temporal annotations.
9. **Research eligibility:** BLOCKED.

### 3.3 FaceForensics++ (registry id `faceforensics++`)

1. **Officially documented annotation format:** NOT VERIFIED in this checkout.
2. **Available temporal granularity:** UNKNOWN; not inspected.
3. **Known label definitions:** UNKNOWN here.
4. **Provenance requirements:** terms compliance, local access request, provenance/consent evidence, authorization.
5. **Licence and access restrictions:** licence `VERIFIED_SOURCE_LINK`; access is request-based; research use is conditional on accepting and complying with the dataset terms.
6. **Identity/source-video grouping availability:** recommended policy `identity`; actual metadata UNVERIFIED.
7. **Local availability:** NOT PRESENT.
8. **Missing evidence:** accepted terms, local copy, checksum manifest, provenance/consent package, authorization, temporal annotations.
9. **Research eligibility:** BLOCKED.

### 3.4 Swecha/community corpus (registry id `swecha-corpus`)

1. **Officially documented annotation format:** NOT VERIFIED in this checkout.
2. **Available temporal granularity:** UNKNOWN; community data must not be presumed to contain deepfake or manipulation annotations.
3. **Known label definitions:** UNKNOWN; labels are part of what the data owner must supply.
4. **Provenance requirements:** data-owner authorization, licence, consent, labels and language metadata.
5. **Licence and access restrictions:** licence `UNVERIFIED`; access requires data-owner approval; registry `research_use.allowed = false`.
6. **Identity/source-video grouping availability:** recommended policy `speaker`; actual metadata UNVERIFIED.
7. **Local availability:** NOT PRESENT.
8. **Missing evidence:** owner authorization, licence, consent, labels, language metadata, temporal annotations.
9. **Research eligibility:** BLOCKED.

## 4. Preserved Governance State

The registry entries were read only. Access, licence, consent, authorization and research-eligibility states are unchanged. Phase 3I does not infer authorization from anything.

## 5. What Would Be Needed to Change a State

A change requires verified evidence supplied by the responsible party: accepted terms, a local verified copy with checksums, provenance and consent records, explicit annotation authorization, and a scoped approval. Software cannot supply or infer these, and Phase 3I does not attempt to obtain them.

## 6. Limitations

- Annotation formats and temporal granularity are marked UNKNOWN because no external data was inspected; this is deliberate, not an omission.
- Registry metadata may itself be stale; it is authoritative only as the repository's recorded state.
- No dataset-specific annotation adapter exists yet for any of these datasets.
