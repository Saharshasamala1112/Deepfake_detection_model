# Phase 3G.3 — DFDC Preview Integrity Report

**Verification date:** 2026-11-29  
**Finding:** `BLOCKED` — no real DFDC Preview files were available for source-video hashing or leakage assessment.  
**Claim boundary:** synthetic Phase 3G.2A fixtures are software tests only and are not included in any count below.

---

## 1. Dataset inventory counts

| Item | Count / finding |
|---|---|
| Configured local roots examined | 1 environment variable slot plus 6 documented project/parent candidates |
| Existing dataset directories found | 0 |
| Root `dataset.json` files parsed | 0 |
| Locally available source videos | 0 |
| Authoritative real records | 0 |
| Authoritative fake records | 0 |
| Method A records | 0 |
| Method B records | 0 |
| `NOT_APPLICABLE` method records | 0 |
| Excluded invalid records | 0; no records were discovered or silently skipped |
| Missing-metadata counts | Not assessed; zero records were available |
| Source SHA-256 hashes calculated | 0 |
| Sample IDs checked | 0 |
| Duplicate-hash groups | Not assessed; zero source files |
| Original/fake source relationships checked | 0 |
| Identity-overlap checks | Not assessed; zero records |
| Source-video overlap checks | Not assessed; zero records |
| Split-group overlap checks | Not assessed; zero records |
| Train/validation/test overlap checks | Not assessed; no split was created |
| Duplicate content across splits | Not assessed; no split was created |
| Research splits created or overwritten | 0 |
| Source media modified | 0 |

“Not assessed” is used instead of zero where no record existed to test the condition; no clean result is claimed.

---

## 2. Existing integrity mechanisms inspected

The Phase 3G.2A implementation provides the following checks, all of which remain in place:

- safe relative-path normalization rejecting absolute paths and `..` traversal;
- rejection of unsupported official metadata fields, aliases that disagree and reserved annotation keys;
- cross-checking of label, method, target identity, swapped identity, target-video ID, clip ID, split assignment and augmentation;
- SHA-256 computation for each mapped source video and for derived frames;
- deterministic opaque sample IDs derived from relative path plus source hash;
- inventory detection of missing files, duplicate hashes, label contradictions, provenance gaps, relationship gaps, unknown groups and official train/test overlap;
- group-aware splitting with `source_video` policy and no unknown-group escape hatch;
- leakage detection over identity, speaker, source video, split group and file hash.

These mechanisms were exercised with synthetic fixtures in Phase 3G.2A. They were not applied to real DFDC files in this phase because none exist locally.

---

## 3. Protected checkpoint integrity

| File | SHA-256 | Result |
|---|---|---|
| `best_model.pth` | `acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb` | Matches the Phase 3G.2A audit value; unchanged. |
| `training/model.pth` | `17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008` | Matches the Phase 3G.2A audit value; unchanged. |

No checkpoint was loaded for training, overwritten, renamed or deleted.

---

## 4. Frame extraction readiness

The shared deterministic extractor was inspected through the Phase 3G.2A implementation and documentation. It provides bounded frame counts, explicit uniform sampling, timestamp capture from video metadata with a frame-index/FPS fallback, resize/dimension validation, versioned config hashes, per-source provenance and output directories outside the source tree.

No frame-extraction smoke test was run in this phase because:

1. no real source video is locally available;
2. no permitted-use evidence or extraction authorization was supplied; and
3. there is no legitimate local file from which to preserve a source SHA-256.

Actual DFDC Preview frame extraction is therefore `BLOCKED`. Extracted frames, if produced later under authorization, must remain derivatives of their source video and must never be treated as independent samples or independent labels.

---

## 5. Split safety

No research split was created or proposed. A future split must keep target videos, swaps derived from them, and related identities together. Randomly splitting individual clips or frames is not permitted. Any future split must be versioned, marked unapproved until governance passes, and checked with the existing leakage detector before use.

See `docs/PHASE_3G_3_EXPERIMENT_READINESS.md` for the resulting gate decision.
