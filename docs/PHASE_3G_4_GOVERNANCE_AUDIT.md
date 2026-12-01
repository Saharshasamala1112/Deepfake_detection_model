# Phase 3G.4 — ForgeryNet Governance and Integrity Audit

**Verification date:** 2026-12-01  
**Governance status:** BLOCKED  
**Integrity status:** BLOCKED  
**Experiment readiness:** BLOCKED

This audit reuses the existing manifest `1.0`, registry/governance `2.0`, group-aware splitting, Phase 3B dataset gate and Phase 3C experiment gate. No guard was relaxed, no parallel registry was created and no owner permission was inferred from public availability.

---

## 1. Registry and governance evidence

| Field | Observed value | Status |
|---|---|---|
| Dataset id | `forgerynet` | IMPLEMENTED AND TESTED |
| Registry version | `2.0` | IMPLEMENTED AND TESTED |
| Registry status | `BLOCKED` | BLOCKED |
| Blocking reason | No authorized local copy, verified integrity manifest, accepted terms or official annotation files are present | BLOCKED |
| Licence status | `VERIFIED_SOURCE_LINK` | BLOCKED |
| Licence accepted | `false` | BLOCKED |
| Source restriction | Non-commercial research and educational purposes per repository README | BLOCKED |
| Access status | `PUBLIC_DOWNLOAD_TERMS_REQUIRED` | BLOCKED |
| Local availability | `NOT_PRESENT`, no registered paths | BLOCKED |
| Research use | Conditional, recorded as `allowed: true` but gated by the blocked registry/licence | BLOCKED |
| Official sources | Four documented URLs only | IMPLEMENTED AND TESTED |

`VERIFIED_SOURCE_LINK` means that a source URL was read; it does not mean terms were accepted. The approval path remains BLOCKED until the owner records acceptance, an authorized local copy is verified and independent review supports a registry change.

---

## 2. Official-source conflicts as governance blockers

| Conflict | Treatment | Status |
|---|---|---|
| Project-page and `Readme.txt` checksum values differ | Hardcoded checksums are forbidden; caller-supplied evidence is mandatory. | BLOCKED |
| 7 versus 15 image-level approach descriptions | Label vocabulary is not inferred; explicit official-line annotations are mandatory. | BLOCKED |
| Original-source CC-BY statement | Not applied as per-file consent, ForgeryNet licence or training permission. | BLOCKED |
| No dataset-root licence file | README restriction alone cannot promote the registry. | BLOCKED |
| OpenDataLab page unreadable here | No mirror licence or access claim is made. | BLOCKED |
| Validation/test identity overlap noted in the paper | Identity/source-disjoint splits must be supplied and checked. | BLOCKED |

---

## 3. Local integrity verification

| Check | Result | Status |
|---|---|---|
| Real local root configured | `INDICDEEPGUARD_FORGERYNET_ROOT` unset; documented candidates absent | BLOCKED |
| Real media files hashed | Zero real files were available | BLOCKED |
| Caller-supplied checksum manifest | Required but not supplied for real data | BLOCKED |
| Official list files | Required but not present in this checkout | BLOCKED |
| Adapter synthetic verification | Tiny generated fixtures verified layout, checksum, line and metadata checks | IMPLEMENTED AND TESTED |
| Source media modification | No original file was written | IMPLEMENTED AND TESTED |

Synthetic verification exercises software behavior only. It does not establish that any local copy is genuine, complete, licensed, consented or suitable for research.

---

## 4. Annotation and group-aware leakage checks

The adapter rejects missing or conflicting evidence rather than repairing it:

- labels must agree with the official binary label and named official line;
- real samples require `manipulation_type: NOT_APPLICABLE`;
- fake samples require an explicit opaque manipulation token;
- every sample needs explicit identity, original-source, licence, consent, collection-source, dataset-version, provenance, split assignment and split group values;
- video samples additionally need an explicit source-video identifier;
- duplicate file hashes, identity/source overlap across official splits and unresolved group metadata remain blocking issues.

No real ForgeryNet identity, consent, source-video or split-group metadata was available. No research split was created or overwritten. Existing group-aware splitting and leakage detection remain unchanged and are covered by the regression suite.

---

## 5. Dataset gate

`build_training_readiness` constructs the existing twelve dataset-gate checks from explicit evidence only:

1. authorized local dataset;
2. dataset identity;
3. dataset version;
4. licence verified;
5. permitted use;
6. consent documented;
7. provenance documented;
8. explicit labels;
9. manipulation labels traceable;
10. identity/source-disjoint splits;
11. duplicate-leakage checks pass;
12. held-out test protected.

For real ForgeryNet data in this checkout, the dataset gate is BLOCKED: there is no authorized local copy, no accepted terms, no permitted-use evidence, no consent/provenance package, no authoritative per-file annotations and no protected split. For synthetic fixtures, explicit labels and traceable manipulations can pass documentation checks while the registry, licence, permitted-use and authorization checks still block research.

---

## 6. Experiment gate and authorization

No `TrainingAuthorization` was created. With no versioned `VisualExperimentConfig`, the experiment gate is BLOCKED. When a caller supplies a configuration, the existing gate is invoked unchanged with `authorization=None`, so it cannot infer approval from dataset availability or synthetic test success.

Training, fine-tuning, held-out evaluation and benchmarking: NOT IMPLEMENTED. No optimizer step, metric table, accuracy claim or generalization claim was produced.

---

## 7. Protected artifacts

| File | SHA-256 | Status |
|---|---|---|
| `best_model.pth` | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` | IMPLEMENTED AND TESTED |
| `training/model.pth` | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` | IMPLEMENTED AND TESTED |

Both values match the prior audit; neither file was modified.

---

## 8. Exact remaining blockers

Real ForgeryNet research remains BLOCKED until the user supplies all of the following:

1. an authorized local root obtained through the documented route;
2. a caller-verified checksum manifest for that exact copy;
3. authoritative official list files and per-file owner annotations naming each list line;
4. explicit binary, triple and 16-class labels with traceable manipulation methods;
5. explicit opaque identity, original-source and split-group metadata;
6. licence, consent, collection-source, dataset-version and annotation-provenance evidence;
7. a protected group-disjoint split and leakage report;
8. copy-specific permitted-use scope and owner-recorded acceptance;
9. a versioned `VisualExperimentConfig` matching the reviewed evidence;
10. a scoped written `TrainingAuthorization` after explicit approval;
11. independent review before the registry entry is promoted.
