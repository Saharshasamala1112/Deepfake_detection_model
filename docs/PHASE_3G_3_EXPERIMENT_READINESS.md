# Phase 3G.3 — DFDC Preview Experiment Readiness

**Verification date:** 2026-11-29  
**Experiment readiness:** `BLOCKED`  
**Training performed:** `NOT IMPLEMENTED`  
**Held-out evaluation performed:** `NOT IMPLEMENTED`

This phase evaluated the existing readiness gate read-only. It did not create a `TrainingAuthorization`, invoke a trainer, access a held-out set or produce a benchmark result.

---

## 1. Gate probe results

| Probe | Result |
|---|---|
| Existing discovery helper with no configured root | `NOT_PRESENT`; scope limited to explicit argument, environment variable and registry paths |
| Read-only onboarding audit with zero records | research status `BLOCKED`; 17 blockers |
| Dataset gate | `BLOCKED`; 12 expected checks present and unmet |
| Authorization evidence | `NOT_SUPPLIED` |
| Experiment gate with no config | `BLOCKED`; blocker: no versioned `VisualExperimentConfig` was supplied |
| Registry `dfdc-preview` entry | `BLOCKED`; licence unaccepted, no local path, research use disallowed |
| Real source files inspected | 0 |
| Frames extracted | 0 |
| Research splits created | 0 |

---

## 2. Mandatory readiness matrix

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Eligible dataset registration | `BLOCKED` | Registry remains `BLOCKED` with no verified local copy. |
| 2 | Verified terms and permitted use | `BLOCKED` | No terms version, acceptance record or permitted-use scope was supplied. |
| 3 | Sufficient provenance and consent evidence | `BLOCKED` | No copy-specific provenance or consent package exists locally. |
| 4 | Authoritative labels | `BLOCKED` | No `dataset.json` or owner annotation file was supplied. |
| 5 | Valid file integrity | `BLOCKED` | Zero source videos available for SHA-256 verification. |
| 6 | Group-aware split integrity | `BLOCKED` | No identity/source grouping metadata and no protected split. |
| 7 | No identity/source leakage | `BLOCKED` | Not assessed; zero records available. A clean synthetic result is not evidence. |
| 8 | Explicit scoped training authorization | `BLOCKED` | No authorization was supplied and none was created. |
| 9 | Versioned experiment configuration | `BLOCKED` | No `VisualExperimentConfig` was supplied. |
| 10 | Matching dataset, split, model and experiment IDs | `BLOCKED` | Cannot be checked without configuration and reviewed split evidence. |

---

## 3. Existing gate preservation

The following contracts were left unchanged:

- manifest schema `1.0`;
- registry/governance schema `2.0`;
- Phase 3C experiment schema `1.0`;
- forensic evidence schema `indicdeepguard_forensic_evidence_v1`;
- the twelve-field dataset gate;
- the experiment gate's requirements for authorization, split set, governance holdout, approval and accepted terms;
- the group-aware splitter and overlap detector;
- the one-logit `(B, 1)` model convention and protected checkpoint files.

No gate was bypassed, disabled or weakened to accommodate missing evidence.

---

## 4. Exact remaining user approval and evidence

Before a new readiness check can be meaningful, the user must supply:

1. DFDC Preview obtained through the official Meta access route and placed at an explicit local root;
2. an opaque version token for that copy;
3. authoritative `dataset.json` metadata and per-file annotations with explicit labels, methods, target/swapped identities, target-video and clip IDs;
4. the owner's personally recorded terms acceptance, permitted research/training scope and redistribution/derivative restrictions;
5. copy-specific provenance and consent documentation;
6. a protected, group-disjoint split reference;
7. a versioned `VisualExperimentConfig` matching the dataset, split, model and experiment IDs;
8. a scoped written `TrainingAuthorization` after explicit approval;
9. an independent registry review that retains `BLOCKED` until the evidence supports a change.

Only after those artifacts exist should the read-only `dfdc-discover`, `dfdc-audit`, `dfdc-split` and `dfdc-readiness` workflow be repeated. A passing documentation gate would still not establish accuracy, generalization or Indic-language validity; those require an independently reviewed experiment under authorization.

---

## 5. Decision

Experiment readiness decision: `BLOCKED`.

No training, fine-tuning, held-out evaluation, benchmark comparison or research claim was produced in Phase 3G.3.
