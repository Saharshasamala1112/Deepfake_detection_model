# Phase 3J — Governance and Authorization Audit

**Status:** IMPLEMENTED AND TESTED (read-only audit); all datasets BLOCKED  
**Date:** 2026-12-09

## 1. Method

The existing registry (`data_engineering/dataset_registry.json`, registry version `2.0`) and the existing Phase 3I governance implementation (`data_engineering/annotation_governance.py`, `data_engineering/governance.py`) were used read-only. No state was changed. No dataset owner was contacted and no terms were accepted.

## 2. Registry State (Unchanged)

| Dataset | Licence | Access | `research_use.allowed` | Registry status |
|---|---|---|---|---|
| DFDC Preview | UNVERIFIED | AWS account + IAM required | `false` | BLOCKED |
| DFDC (full) | UNVERIFIED | Platform or request required | `true` (conditional on verifying terms) | BLOCKED |
| ForgeryNet | VERIFIED SOURCE LINK | Public download + terms | `true` (conditional, non-commercial research) | BLOCKED |
| FaceForensics++ | VERIFIED SOURCE LINK | Request required | `true` (conditional on terms) | BLOCKED |
| Swecha/community | UNVERIFIED | Data-owner approval | `false` | BLOCKED |

`VERIFIED SOURCE LINK` means the official source page was recorded; it is **not** accepted terms, a permission grant or a verified data licence.

## 3. Existing Governance Verdict

`validate_governance([])` (empty manifest, registry-driven) returns:

- `research_readiness_status`: **BLOCKED**
- `counts.research_eligible`: **0**
- Global blocker: "No sample is research-eligible: synthetic fixtures are software tests and all external datasets are blocked pending authorised local data."
- Per-dataset blockers include: DFDC (no local copy, unverified licence), DFDC Preview, ForgeryNet (no authorized copy, no integrity manifest, no accepted terms, no official annotations), FaceForensics++ (no approved access, no local copy, no source-video/identity annotation), Swecha (no owner authorization).

## 4. Evidence Assessment per Dataset

Independent evidence categories (from the Phase 3I governance contract):

| Evidence | DFDC Preview | DFDC | FF++ | ForgeryNet | Swecha |
|---|---|---|---|---|---|
| Dataset provenance | MISSING | MISSING | MISSING | MISSING | MISSING |
| Licence and terms | UNVERIFIED | UNVERIFIED | UNVERIFIED (link only) | UNVERIFIED (link only) | UNVERIFIED |
| Data-owner authorization | MISSING | MISSING | MISSING | MISSING | MISSING |
| Consent evidence | MISSING | MISSING | MISSING | MISSING | MISSING |
| Speaker authorization | MISSING | MISSING | MISSING | MISSING | MISSING |
| Annotation usage authorization | MISSING | MISSING | MISSING | MISSING | MISSING |
| Annotation provenance/format | MISSING | MISSING | MISSING | MISSING | MISSING |
| Access approval | MISSING | MISSING | MISSING | MISSING | MISSING |
| Responsible approval record | MISSING | MISSING | MISSING | MISSING | MISSING |

No item can be marked `VERIFIED` from the repository alone.

## 5. Distinctions Enforced

- Public availability is **not** research authorization.
- A software licence is **not** a data licence.
- Owning an AWS account (or IAM credentials) is **not** dataset authorization; DFDC Preview requires both access and terms/provenance/consent evidence.
- An annotator's approval is **not** speaker consent.
- Code integration (adapter/onboarding) is **not** acquisition or authorization.
- A local copy, if one appeared, would still not imply eligibility.
- Synthetic fixtures and test references are explicitly rejected as governance evidence by Phase 3I.

## 6. Required Evidence to Unblock

For any dataset: accepted terms with a recorded reference, owner authorization, provenance and consent package, annotation usage authorization, access approval and a responsible approval record. Each must be supplied by the responsible party; this repository cannot obtain or infer them.

## 7. Conclusion

Every dataset remains BLOCKED. No governance, consent, licence or eligibility state was changed.
