# Phase 3I — Data Governance Protocol

**Status:** IMPLEMENTED AND TESTED (software protocol only)  
**Date:** 2026-12-09  
**Module:** `data_engineering/annotation_governance.py`

## 1. Purpose

Define the documented evidence required before temporal annotations can be considered research-authorized, and the readiness gates that refuse to pass on absent evidence. Governance here is documentation validation, not independent authentication.

## 2. Governance Evidence Schema

Schema: `indicdeepguard_annotation_governance_v1`, version `1.0`.

```json
{
  "schema": "indicdeepguard_annotation_governance_v1",
  "schema_version": "1.0",
  "dataset_id": "OPAQUE_DATASET_ID",
  "items": {
    "dataset_source": {"status": "VERIFIED", "reference": "OPAQUE_REF"},
    "licence": {"status": "VERIFIED", "reference": "OPAQUE_REF"}
  }
}
```

Statuses: `VERIFIED`, `UNVERIFIED`, `MISSING`, `DENIED`, `NOT_APPLICABLE`.

Item IDs: `dataset_source`, `dataset_version`, `acquisition_reference`, `file_checksum`, `file_provenance`, `licence`, `licence_terms`, `commercial_use`, `consent`, `speaker_authorization`, `annotation_authorization`, `research_purpose`, `access_approval`, `retention`, `redistribution`, `evidence_review`, `responsible_approval`.

Always-required items: `dataset_source`, `dataset_version`, `acquisition_reference`, `file_checksum`, `file_provenance`, `licence`, `licence_terms`, `annotation_authorization`, `research_purpose`, `access_approval`, `evidence_review`, `responsible_approval`.

Conditionally required: `consent` (human-subject data), `speaker_authorization` (speaker identity), `redistribution` (planned redistribution), `commercial_use` (planned commercial use).

`NOT_APPLICABLE` is only permitted for `commercial_use`, `consent`, `speaker_authorization` and `redistribution`, and never when the item is required.

## 3. Non-Negotiable Distinctions

- **Public availability is not research authorization.** No status is satisfied by "it is online".
- **A software licence is not a data licence.** `licence` and `licence_terms` refer to the dataset terms.
- **Annotator approval is not speaker consent.** `annotation_authorization` and `consent`/`speaker_authorization` are separate items.
- **No inference of voice-cloning, identity manipulation or redistribution permission.** Each remains blocked unless explicitly documented.
- **Synthetic/software-test references are not evidence.** A VERIFIED item whose reference contains `SOFTWARE_TEST`, `SYNTHETIC` or `FIXTURE` is blocked.
- **A VERIFIED status records a caller-supplied reference only.** This repository does not contact owners or authenticate documents.

## 4. Blocking Rules

An item blocks readiness when it is:

- required but absent (`missing:<item>`);
- `MISSING` or `UNVERIFIED` (`unverified:<item>`);
- `DENIED` (`denied:<item>`), whether required or not;
- `NOT_APPLICABLE` where not allowed (`not_applicable:<item>`);
- backed only by synthetic/software-test evidence (`software_test_evidence:<item>`).

Missing `retention` is a warning, not a blocker. `VERIFIED` without a reference is a warning.

## 5. Readiness Gates A-I

The gate is cumulative. Each stage passes only when its evidence is explicit.

| Stage | Requirement |
|---|---|
| A. Schema-valid | Every annotation document passes structural validation |
| B. Annotation-complete | A passes and no recommended field is missing |
| C. Provenance-verified | Provenance, checksum, evidence-review and approval items VERIFIED |
| D. Licence-verified | `licence` and `licence_terms` (plus conditional items) VERIFIED |
| E. Consent/authorization-verified | Annotation authorization, research purpose, access approval (plus conditional consent/speaker items) VERIFIED |
| F. Annotation-reviewed | Every annotation approved |
| G. Leakage-safe | No unresolved identity/source/hash leakage; unknown identity mappings block |
| H. Split-ready | G passes and a complete group-aware split assignment exists |
| I. Experiment-ready | H passes and an existing Phase 3C experiment gate report is not `BLOCKED` |

Overall status is `READY` only when all nine stages pass; otherwise `BLOCKED`. `research_eligible` is exactly `overall_status == "READY"`. No stage ever converts `UNKNOWN` into `PASSED`.

Passing gate A alone (schema-valid) never makes a dataset research eligible.

## 6. Integration With Phase 3C

Stage I consumes the existing `core.experiments.gate.ExperimentGateReport` (or its serialized mapping). It never relaxes or duplicates the Phase 3C checks; a missing gate report is `BLOCKED`, and a `BLOCKED` gate keeps the whole assessment blocked.

## 7. Bundle Format

`indicdeepguard_annotation_bundle_v1`:

```json
{
  "schema": "indicdeepguard_annotation_bundle_v1",
  "dataset_id": "OPAQUE_DATASET_ID",
  "annotations": [ ...temporal annotation documents... ],
  "governance": { ...governance evidence... },
  "splits": {"train": ["ANN_0001"], "val": [], "test": []},
  "group_policy": "identity",
  "allow_unknown_groups": false,
  "requires_consent": true,
  "requires_speaker_authorization": false,
  "redistribution_planned": false,
  "commercial_use_planned": false,
  "require_uncertainty": false,
  "experiment_gate": { "status": "READY", "blockers": [] }
}
```

`assess_annotation_bundle` returns a report with per-document validation, governance, leakage and readiness sections under schema `indicdeepguard_temporal_annotation_readiness_v1`.

## 8. CLI

```
python -m data_engineering.cli annotation-validate --annotations FILE [FILE...]
python -m data_engineering.cli annotation-audit --annotations FILE [FILE...]
python -m data_engineering.cli annotation-leakage --bundle FILE
python -m data_engineering.cli annotation-readiness --bundle FILE
```

All commands are read-only with respect to datasets. `--output` writes JSON through the existing no-overwrite report helper (`--force` to replace).

## 9. Governance Boundaries

- No dataset registry entry or eligibility state is changed by Phase 3I.
- No dataset is acquired, inspected or contacted.
- Local file presence is not treated as authorization.
- Synthetic fixtures are never registered as research data.

## 10. Limitations

- Evidence references are opaque strings; authenticity is a human/legal process.
- The gate checks documentation structure, not legal validity.
- No real authorized dataset exists in this checkout, so every real assessment is `BLOCKED`.
