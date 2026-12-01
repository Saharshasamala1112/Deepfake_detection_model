# Phase 3G — Data Governance Findings

**Phase:** Phase 3G — authorized real-data integration and research validation.  
**Date:** 2026-11-29.  
**Governance tooling status:** `IMPLEMENTED AND TESTED`.  
**Real-data governance status:** `BLOCKED` — zero research-eligible samples exist in this checkout.  

This document uses only the permitted engineering status labels: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`. It preserves the existing governance contracts and adds no competing registry, manifest schema or eligibility rule.

---

## 1. Preserved contracts

| Contract | Preserved value | Evidence |
|---|---|---|
| Manifest schema | `1.0` | `data_engineering/manifest.py`: `SCHEMA_VERSION = "1.0"` |
| Registry / governance version | `2.0` | `data_engineering/dataset_registry.json`: `registry_version: "2.0"` |
| Governance report schema | `1.0` | `data_engineering/governance.py` report payload |
| Experiment schema | `1.0` | `core/experiments/config.py`: `EXPERIMENT_SCHEMA_VERSION = "1.0"` |
| Forensic evidence schema | `indicdeepguard_visual_forensics_v1` | Phase 3F report contract; unchanged |
| Sentinels | `UNKNOWN`, `UNAVAILABLE`, `NOT_APPLICABLE` | `data_engineering/manifest.py` |
| Governance primary classes | `research_eligible`, `licence_review`, `consent_review`, `rejected`, `technically_valid` | `data_engineering/governance.py` |
| Final engineering status vocabulary | The five permitted labels listed above | `data_engineering/registry.json` status vocabulary and all phase reports |

No schema migration was attempted. No registry entry was silently promoted. No `licence.accepted` value was changed.

---

## 2. Manifest rules retained

All 18 manifest fields remain required:

`schema_version`, `sample_id`, `file_path`, `modality`, `label`, `manipulation_type`, `dataset_source`, `original_source_id`, `identity_id`, `speaker_id`, `language`, `dialect`, `license`, `consent_status`, `collection_source`, `split_group`, `file_hash`, `metadata`.

Key retained rules:

- `file_hash` must be a lowercase 64-hex SHA-256 value or an explicit sentinel accepted only where the validator allows it.
- `label` must be one of `real`, `fake`, `UNKNOWN`; a `fake` sample cannot declare `manipulation_type=NOT_APPLICABLE`, and a `real` sample cannot declare an unsupported manipulation type.
- `identity_id`, `speaker_id`, `split_group` and `original_source_id` must be opaque tokens or explicit sentinels; raw personal identifiers are rejected.
- `metadata` must not contain forbidden personal/secret key names.
- Duplicate `sample_id` values are rejected by default.
- Unknown top-level fields are rejected; extra data belongs in `metadata`.

Phase 3G did not add or relax any manifest rule.

---

## 3. Candidate classification under the existing governance framework

The six specifically requested external candidates are all classified `BLOCKED` in the existing registry. The local synthetic fixture is `IMPLEMENTED AND TESTED` as software tooling but has `research_use.allowed=false`.

| Candidate | Registry id | Local availability | Licence status | `licence.accepted` | Research use | Registry status |
|---|---|---|---|---|---|---|
| FaceForensics++ | `faceforensics++` | `NOT_PRESENT` | `VERIFIED_SOURCE_LINK` | `false` | Conditional on user-accepted terms | `BLOCKED` |
| Celeb-DF v2 | `celeb-df-v2` | `NOT_PRESENT` | `VERIFIED_SOURCE_LINK` | `false` | Conditional on accepted terms/source provenance | `BLOCKED` |
| DFDC | `dfdc` | `NOT_PRESENT` | `UNVERIFIED` | `false` | Conditional on verifying and accepting terms | `BLOCKED` |
| DeeperForensics-1.0 | `deeperforensics-1.0` | `NOT_PRESENT` | `VERIFIED_SOURCE_LINK` | `false` | Conditional on non-commercial research acceptance | `BLOCKED` |
| ForgeryNet | `forgerynet` | `NOT_PRESENT` | `VERIFIED_SOURCE_LINK` | `false` | Conditional on non-commercial research/education acceptance | `BLOCKED` |
| WildDeepfake | `wilddeepfake` | `NOT_PRESENT` | `UNVERIFIED` | `false` | Conditional on authoritative source, agreement and privacy controls | `BLOCKED` |
| Synthetic fixtures | `synthetic_test_fixture` | `PRESENT` | `TEST_FIXTURE_OWN_GENERATED` | `false` | Explicitly disallowed | `IMPLEMENTED AND TESTED`, not research-eligible |

Governance output for `examples/synthetic_manifest.jsonl` classifies all 12 records as `technically_valid`, zero as `research_eligible`, and sets `research_readiness_status` to `BLOCKED`. The global blocker is:

> No sample is research-eligible: synthetic fixtures are software tests and all external datasets are blocked pending authorised local data.

---

## 4. How a sample becomes research-eligible

`validate_governance()` applies all of the following checks. A failure downgrades the sample; it is never silently accepted.

1. The record is schema-valid under manifest `1.0`.
2. The record is not blocked by the Swecha policy.
3. If file checking is enabled, the file exists and its SHA-256 matches the manifest.
4. `dataset_source`, `original_source_id` and `collection_source` are explicit, non-sentinel provenance values.
5. A registry entry matches `dataset_source`.
6. The registry entry is not `BLOCKED`.
7. The licence status is neither `UNVERIFIED` nor empty, and `licence.accepted=true` is recorded by the data owner.
8. `consent_status` is `CONSENTED` or `NOT_APPLICABLE`; `NOT_CONSENTED` is rejected, while pending/unknown values are held for review. Swecha records require explicit `CONSENTED`.
9. Explicit leakage group metadata is present.
10. The sample is not part of a duplicate-hash group.
11. `research_use.allowed=true` and `local_availability.status=PRESENT` in the registry.
12. At least one sample is research-eligible; otherwise the whole report is `BLOCKED`.

A passed governance check records documentation evidence only. It does not establish accuracy, research validity or generalization.

---

## 5. Label, manipulation and inference policy

- Real/fake labels must come from authoritative metadata or an explicitly selected adapter contract.
- `GenericFolderAdapter` may treat `real/` and `fake/` folder names as explicit labels only because it records `metadata.label_source="explicit_folder_name"` and warns that folder labels are annotations, not content-derived labels. This is a software onboarding contract, not a source of research permission.
- Phase 3G does not create a dataset-specific adapter and does not infer labels from arbitrary filenames or folder names.
- Manipulation type, identity, speaker, language, dialect, consent and source-video relationships are never inferred. Unknown values remain explicit sentinels or blockers.
- Authentic speech is not treated as a deepfake dataset. community-contributed/Swecha data requires owner authorization, explicit manipulation labels, consent and language/dialect metadata before any evaluation.

---

## 6. Leakage and split governance

The existing group-aware splitter is retained:

- policies: `identity`, `speaker`, `source_video`, `split_group`, `none`;
- `none` is explicitly non-leakage-safe and is not acceptable for research splits;
- duplicate file hashes are detected and kept in a single split;
- explicit group metadata is required unless sample-level splitting is consciously allowed;
- post-assignment overlap verification covers identity, speaker, source video, split group and file hash;
- empty splits, unknown labels, missing hashes and overlap failures raise `SplitError`;
- protocol reports record seed, ratios, class distributions, duplicate hashes, warnings and explicit overlap results.

Phase 3G does not weaken any check. If identity or source-video metadata is unavailable, the exact blocker must be reported and the split must not be used for research.

---

## 7. Governance audit commands and expected outcomes

The following commands were reused in read-only or temporary-output mode. They are tooling checks, not research runs.

```bash
python3 -m data_engineering.cli registry
python3 -m data_engineering.cli adapters
python3 -m data_engineering.cli validate \
  --manifest examples/synthetic_manifest.jsonl --check-files
python3 -m data_engineering.cli governance \
  --manifest examples/synthetic_manifest.jsonl --base-dir examples \
  --json-report /tmp/opencode/phase3g_governance.json --force
python3 -m data_engineering.cli split \
  --manifest examples/synthetic_manifest.jsonl --base-dir examples \
  --output-dir /tmp/opencode/phase3g_split \
  --ratios 0.5 0.25 0.25 --seed 20261129 \
  --group-policy identity --force
python3 -m data_engineering.cli protocol \
  --manifest examples/synthetic_manifest.jsonl --base-dir examples \
  --scenario cross_dataset --output /tmp/opencode/phase3g_cross_dataset.json --force
python3 -m data_engineering.cli training-readiness \
  --manifest examples/synthetic_manifest.jsonl
```

Expected outcomes on the current checkout:

| Command | Expected result | Exit code |
|---|---|---|
| `registry` | Registry `2.0`; 13 external entries `BLOCKED`; one synthetic entry not research-eligible | 0 |
| `adapters` | Generic folder adapter available; all named external adapters `BLOCKED_NOT_AVAILABLE` | 0 |
| `validate --check-files` | Synthetic manifest schema-valid and hashes match fixtures | 0 |
| `governance` | `research_readiness_status=BLOCKED`; `research_eligible=0` | 2 |
| `split` on synthetic fixture | Tooling-only split completes with no overlap warnings; not research data | 0 |
| `protocol --scenario cross_dataset` | `BLOCKED`; at least two explicit `dataset_source` values required | 2 |
| `training-readiness` | `real_dataset_training=BLOCKED`; no optimizer step or checkpoint write | 2 |

An exit code of `2` with an explicit `BLOCKED` result is the correct, evidence-backed outcome. It is not a failed installation.

---

## 8. Findings and required user decisions

| Finding | Status | Required decision or evidence |
|---|---|---|
| No eligible local real dataset | `BLOCKED` | Provide an authorized local dataset root and version |
| No accepted licence or permitted-use record | `BLOCKED` | Data owner must accept and record exact terms outside this workflow |
| No consent/provenance package | `BLOCKED` | Provide consent, collection and annotation provenance documentation |
| No authoritative annotations | `BLOCKED` | Provide explicit labels, manipulation types, identity/source-video metadata and existing splits |
| Zero research-eligible samples | `BLOCKED` | Re-run governance after authorized onboarding; do not override the blocker |
| Swecha / Telugu data | `BLOCKED` | Provide owner authorization, consent, language/dialect metadata and explicit manipulation labels; no voice cloning or label inference |
| Governance tooling | `IMPLEMENTED AND TESTED` | Reuse unchanged; do not create a competing registry or manifest schema |

## 9. Exact next required action

Provide the missing authorization and provenance evidence for one real dataset, then run the existing governance and split tooling against that dataset. Until a governance report classifies every split sample as `research_eligible`, real-data training and research claims remain `BLOCKED`.
