# Phase 3G.2A — DFDC Preview Governance Audit

**Status:** governance/readiness tooling implemented; real research `BLOCKED`.  
**Claim boundary:** this audit records documentation readiness only. No dataset was authorized, no terms were accepted, no `TrainingAuthorization` was created, no model was trained and no performance result is claimed.

Phase 3G.2A reuses the existing manifest `1.0`, registry/governance `2.0`, group-aware splitting, Phase 3B dataset gate and Phase 3C experiment gate. No guard was relaxed and no competing gate was added.

---

## 1. Registry state

`data_engineering/dataset_registry.json` was updated additively:

| Entry | State before | State after | Purpose |
|---|---|---|---|
| `dfdc` | `BLOCKED` stub | unchanged | Pre-existing full-DFDC identity; not used as a Preview alias. |
| `dfdc-preview` | absent | `BLOCKED`, `licence.accepted: false`, `local_availability.status: NOT_PRESENT`, `research_use.allowed: false` | Dedicated Phase 3G.2A Preview adapter and readiness entry. |
| `forgerynet` | `BLOCKED` | unchanged | Separate future integration. |
| `faceforensics++` | `BLOCKED` | unchanged | Separate Phase 3G.1 integration. |

The entry records the two authoritative sources and verified claims only. It does not record accepted terms, a verified local copy or permission.

---

## 2. Discovery gate

`dfdc-discover`, `dfdc-audit` and `dfdc-readiness` check only:

1. an explicit root argument;
2. `INDICDEEPGUARD_DFDC_PREVIEW_ROOT`;
3. approved registry paths.

No filesystem-wide search is performed. Recognized layouts require root-level `dataset.json` with `train` and `test` objects. Statuses are:

- `NOT_PRESENT`;
- `PRESENT_BUT_INVALID`;
- `PRESENT_GOVERNANCE_BLOCKED`;
- `PRESENT` only when in-memory evidence is complete, not because the committed registry was changed.

Current real-data state: the environment variable is unset and all explicit repository/parent candidates were missing. Synthetic test roots are software fixtures only.

---

## 3. Inventory and leakage checks

`build_inventory` reports, without repairing data:

| Check | Blocking condition |
|---|---|
| File existence | A manifest entry resolves to a missing file. |
| SHA-256 integrity | Recomputed hash differs from the manifest or cannot be read. |
| Duplicate hashes | The same content appears in more than one record; protected by split grouping. |
| Label contradictions | Real/fake label conflicts with method, swapped identity or `label_source`. |
| Provenance gaps | Dataset source, original source or collection source is missing/sentinel. |
| Annotation gaps | Official filename, provenance or dataset version is missing/sentinel. |
| Relationship gaps | Target-video or clip ID is missing/sentinel. |
| Unknown groups | Identity, original source, source video or split group is missing. |
| Official split overlap | The same identity appears in official `train` and `test` assignments. |
| Split overlap | Identity, speaker, source video, split group or hash crosses assigned splits. |

`dfdc-split` has no `--allow-unknown-groups` option. A protected split cannot be created from missing grouping metadata.

---

## 4. Twelve dataset-gate conditions

The existing `core.training.gate.check_dataset_gate` contract supplies the twelve expected fields. Values come only from explicit artifacts and the existing registry/governance reports.

| # | Gate field | Evidence used by Phase 3G.2A |
|---|---|---|
| 1 | `authorized_local_dataset` | Recognized local root plus a registry entry marked `PRESENT`. |
| 2 | `dataset_identity` | `dfdc-preview` registry display name under a verified local path. |
| 3 | `dataset_version` | One opaque owner-supplied version shared by all records. |
| 4 | `licence_verified` | Non-unverified registry licence, recorded owner acceptance and non-test authorization evidence. |
| 5 | `permitted_use` | Registry `research_use.allowed`, accepted terms and explicit evidence `permitted_use`. |
| 6 | `consent_documented` | Explicit `CONSENTED` or justified `NOT_APPLICABLE` status on every record. |
| 7 | `provenance_documented` | Dataset source, collection source, original source, annotation provenance, version, target video and clip IDs. |
| 8 | `explicit_labels` | Real/fake labels from official metadata cross-checked with annotations. |
| 9 | `manipulation_labels_traceable` | `NOT_APPLICABLE` for real; `METHOD_A`/`METHOD_B` plus provenance for fake. |
| 10 | `identity_source_disjoint_splits` | Clean split-overlap check and no official train/test identity overlap. |
| 11 | `duplicate_leakage_checks_pass` | Duplicate-hash groups are kept together and split checks pass. |
| 12 | `held_out_test_protected` | A validated split with a protected `test` partition. |

An extra informational count, `research_eligible_samples`, is reported but is not one of the twelve gate fields and cannot bypass a blocker.

---

## 5. Experiment gate refusal

`build_experiment_readiness` passes `authorization=None` by design. With no config it returns `BLOCKED` and requires a versioned `VisualExperimentConfig`. With a config, the existing experiment gate still requires:

- a scoped `TrainingAuthorization`;
- a verified `ExperimentSplitSet`;
- governance evidence with a protected holdout;
- `explicit_training_approval=True` in the training config;
- dataset terms explicitly accepted and recorded by the data owner.

The workflow never constructs the authorization object. A clean inventory or split does not remove these blockers.

---

## 6. Required user inputs still absent

1. The user must personally review the official DFDC terms and record the exact permitted-use scope.
2. The user must personally obtain the DFDC Preview release through the documented AWS/IAM process and supply its explicit local root.
3. The user must supply an opaque dataset version for that specific local copy.
4. The user must supply authoritative `dataset.json` metadata plus per-file annotations with explicit labels, methods, target/swapped identities, source-video/clip IDs, licence, consent and provenance.
5. The user must supply provenance and consent evidence for that copy.
6. The user must supply a protected group-disjoint split reference.
7. The user must supply a versioned `VisualExperimentConfig` whose dataset, split, model and experiment identifiers match the reviewed evidence.
8. The user must supply a scoped written `TrainingAuthorization` after explicit approval.
9. A human reviewer must update the `dfdc-preview` registry entry from `BLOCKED`.

---

## 7. Explicit non-claims

- DFDC Preview is not treated as the full 124K-video DFDC competition dataset.
- ForgeryNet, FaceForensics++ and local synthetic fixtures are not mixed with Preview evidence.
- Published actor-agreement statements are not a local consent record.
- No accuracy, precision, recall, F1, calibration, generalization, robustness or Indic-language result is claimed.
- No model checkpoint was written and no optimizer step was run.

See [`docs/PHASE_3G_2A_IMPLEMENTATION_REPORT.md`](PHASE_3G_2A_IMPLEMENTATION_REPORT.md) for the final verification record.
