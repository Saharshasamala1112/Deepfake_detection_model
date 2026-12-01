# Phase 3G.3 — DFDC Preview Governance Audit

**Verification date:** 2026-11-29  
**Finding:** `BLOCKED` — no authorized local DFDC Preview copy or local governance evidence is available.  
**Claim boundary:** official source statements are dataset context, not proof of rights for this local copy.

This audit inspects available evidence only. It does not accept terms, infer permission, contact owners, create authorization, promote the registry, train or evaluate.

---

## 1. Evidence vocabulary

| Status | Meaning used in this audit |
|---|---|
| `VERIFIED` | Local, owner-supplied evidence was inspected and supports the item for this specific copy. |
| `UNVERIFIED` | An official source makes a general statement, but no local evidence verifies it for this copy. |
| `MISSING` | No required local evidence was supplied. |
| `CONFLICT` | Two supplied local records disagree; no silent repair is permitted. |
| `NOT_APPLICABLE` | The item belongs to a different dataset release or is outside the Preview scope. |

No item was marked `VERIFIED` in this phase.

---

## 2. Registry evidence

| Field | Observed value |
|---|---|
| Registry dataset ID | `dfdc-preview` |
| Status | `BLOCKED` |
| Official sources | Meta DFDC page and arXiv:1910.08854 only |
| Licence status | `UNVERIFIED` |
| Licence accepted | `false` |
| Licence source URL | null |
| Local availability | `NOT_PRESENT`, no paths |
| Research use allowed | `false` |
| Research-use reason | Authoritative terms, permitted-use scope, provenance/consent evidence and a verified local copy are required. |

The `dfdc` and `forgerynet` stubs remain separate and `BLOCKED`. Full-DFDC competition terms and Kaggle rules are not applied to the Preview copy.

---

## 3. Governance evidence matrix

| # | Required item | Status | Evidence and limitation |
|---|---|---|---|
| 1 | Dataset terms and applicable version | `MISSING` | Registry licence is unverified with no source URL; no local terms file or version-specific terms record was supplied. |
| 2 | User accepted the applicable terms | `MISSING` | Registry `licence.accepted` is `false`; no owner evidence of acceptance exists. The agent performed no acceptance action. |
| 3 | Permitted research and model-training use | `MISSING` | Registry research use is disallowed; no exact permitted-use scope was supplied. |
| 4 | Redistribution and derivative-work restrictions | `MISSING` | No authoritative local terms text or owner notes were supplied. |
| 5 | Dataset provenance for this copy | `MISSING` | No acquisition record, checksum manifest, source release identifier or owner provenance package was supplied. |
| 6 | Actor/likeness consent information | `UNVERIFIED` | Official sources state actors agreed to likeness use; that general statement is not a local consent record for this copy. No per-actor or copy-level consent package was supplied. |
| 7 | Annotation authority and label provenance | `MISSING` | No `dataset.json`, annotation file, annotator authority record or label-source documentation was supplied. |
| 8 | Original-source relationships | `MISSING` | No target-video/original-source tokens or authoritative relationship records were supplied. |
| 9 | Identity and target-video grouping | `MISSING` | No identity/group metadata was supplied; no protected split could be assessed. |
| 10 | Proposed use within permission scope | `MISSING` | The proposed use is real-data visual modeling; no verified scope covers it and no scoped authorization exists. |

Boundary items:

| Item | Status | Evidence |
|---|---|---|
| Full-DFDC/Kaggle competition rules | `NOT_APPLICABLE` | Preview is a separate release; no full-DFDC access or rules were assumed. |
| Conflicting local governance records | `CONFLICT` | 0 observed; no local records were available to compare. |
| Locally verified governance facts | `VERIFIED` | 0. |
| General official statements about actor agreements | `UNVERIFIED` | Present in official sources but not copy-specific evidence. |

---

## 4. Existing authorization schema limitation

The Phase 3G.2A authorization-evidence reader can summarize an owner-supplied JSON record containing an evidence ID, source URL, terms URL, acceptor token, timestamp, permitted-use scope, local-copy flag and software-test flag. It cannot itself verify legitimacy, acceptance, provenance or consent.

That limitation is deliberate: the gate is not weakened. `SOFTWARE_TEST_ONLY`, incomplete or invalid evidence cannot support research use. In this phase, no authorization file was supplied; the readiness probe reported authorization evidence as `NOT_SUPPLIED`.

---

## 5. Gate observations

The read-only onboarding audit produced 17 blockers, including:

- no local copy found;
- no accepted terms or permitted-use evidence;
- no consent or provenance package;
- no authoritative annotations;
- no verified local dataset registration;
- no identity/source grouping or protected holdout;
- no scoped `TrainingAuthorization`.

The dataset gate remained `BLOCKED` with all twelve expected fields present as unmet checks. The experiment gate remained `BLOCKED` because no versioned `VisualExperimentConfig` or scoped authorization was supplied.

---

## 6. Decision

Governance decision: `BLOCKED`.

A locally present dataset, a successful adapter, synthetic tests or official descriptions of actor agreements would not be sufficient. The user must personally obtain and review the copy-specific evidence listed in `docs/PHASE_3G_3_DFDC_ONBOARDING_REPORT.md` before the registry entry can be reconsidered by an independent reviewer.
