# Phase 3G.4 — ForgeryNet Integrity Report

**Verification date:** 2026-12-01  
**Finding:** `BLOCKED` — no real ForgeryNet files were available for source hashing, duplicate detection, identity/source overlap checks or split preparation.  
**Claim boundary:** synthetic Phase 3G.4 fixtures are software tests only and are not included in any count below.

---

## 1. Dataset inventory counts

| Item | Count / finding |
|---|---|
| Configured local roots examined | 1 environment variable slot plus explicit/registry candidate roots |
| Existing dataset directories found | 0 |
| Official list files parsed | 0 |
| Locally available source media files | 0 |
| Authoritative real records | 0 |
| Authoritative fake records | 0 |
| Manipulation methods recorded | 0 |
| `NOT_APPLICABLE` method records | 0 |
| Excluded invalid records | 0; no records were discovered or silently skipped |
| Missing-metadata counts | Not assessed; zero records were available |
| Source SHA-256 hashes calculated | 0 |
| Sample IDs checked | 0 |
| Duplicate-hash groups | Not assessed; zero source files |
| Original/fake source relationships checked | 0 |
| Identity-overlap checks | Not assessed; zero records |
| Source-video overlap checks | Not assessed; zero records |
| Split-group overlap checks | Not assessed; no split was created |
| Train/validation/test overlap checks | Not assessed; no split was created |
| Duplicate content across splits | Not assessed; no split was created |
| Research splits created or overwritten | 0 |
| Source media modified | 0 |

“Not assessed” is used instead of zero where no record existed to test the condition; no clean result is claimed.

---

## 2. Existing integrity mechanisms inspected

The Phase 3G.4 read-only adapter provides the following checks, all of which remain in place:

- safe relative-path normalization rejecting absolute paths and `..` traversal;
- caller-supplied SHA-256 or MD5 integrity manifest verification with no hardcoded dataset checksum;
- layout checks for the documented split, media and localization directory names;
- official-list line cross-checks against annotation evidence;
- SHA-256 computation for each mapped source file;
- deterministic opaque sample IDs derived from relative path plus file hash;
- inventory detection of missing files, hash mismatches, label contradictions, provenance gaps, annotation gaps, group gaps and official train/test overlaps;
- duplicate-hash detection;
- group-aware splitting with source-video policy and no unknown-group escape hatch;
- leakage detection over identity, source video, split group and file hash.

These mechanisms were exercised with synthetic fixtures in Phase 3G.4. They were not applied to real ForgeryNet files in this phase because none exist locally.

---

## 3. Protected checkpoint integrity

| File | SHA-256 | Result |
|---|---|---|
| `best_model.pth` | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` | Matches the prior audit value; unchanged. |
| `training/model.pth` | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` | Matches the prior audit value; unchanged. |

No checkpoint was loaded for training, overwritten, renamed or deleted.

---

## 4. Frame extraction readiness

Phase 3G.4 did not add a dedicated frame extraction command; the existing deterministic frame tooling is reused only through the existing visual contracts.

No frame-extraction smoke test was run in this phase because:

1. no real source video is locally available;
2. no permitted-use evidence or extraction authorization was supplied; and
3. there is no legitimate local file from which to preserve a source SHA-256.

Extracted frames, if produced later under authorization, must remain derivatives of their source video and must never be treated as independent samples or independent labels.

---

## 5. Split safety

No research split was created or proposed. A future split must keep target videos, swaps derived from them, and related identities together. Randomly splitting individual clips or frames is not permitted. Any future split must be versioned, marked unapproved until governance passes, and checked with the existing leakage detector before use.

---

## 6. Findings

| Area | Finding | Status |
|---|---|---|
| Local dataset presence | No configured or registered local root existed | `BLOCKED` |
| Real media hashing | Zero real files were available to hash | `BLOCKED` |
| Caller-supplied integrity manifest | Required but not supplied for real data | `BLOCKED` |
| Duplicate hashes | Not assessed; no source files | `BLOCKED` |
| Identity/source overlap | Not assessed; no records | `BLOCKED` |
| Source-video overlap and split leakage | Not assessed; no split created | `BLOCKED` |
| Protected checkpoints | Hashes unchanged and verified | `IMPLEMENTED AND TESTED` |

Overall integrity and research-readiness posture: **BLOCKED**. The adapter blocks missing checksums, mismatched checksums, missing official-line evidence, contradictory labels, missing group metadata and official-split overlaps, and no research split was created or overwritten.
