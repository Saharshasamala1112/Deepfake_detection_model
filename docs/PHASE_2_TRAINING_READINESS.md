# IndicDeepGuard Phase 2 — Training Pipeline Readiness

**Status: PARTIALLY IMPLEMENTED** (interfaces verified with synthetic fixtures;
no real training run performed).  
**Real-data training: BLOCKED** — no authorised labelled dataset is present.

Phase 2 checks that data can reach the existing Phase 0 model without changing
the model architecture, training objective, threshold or checkpoint files.

---

## 1. What is ready

| Component | Status | Evidence |
|---|---|---|
| Canonical image model (`core/model.py`) | `IMPLEMENTED AND TESTED` | Phase 0 tests and checkpoint compatibility checks |
| Manifest image loader (`core/dataset.py`) | `IMPLEMENTED AND TESTED` | Synthetic manifest loader and DataLoader smoke test |
| Safe checkpoint loading (`core/checkpoint.py`) | `IMPLEMENTED AND TESTED` | `weights_only=True` and strict key/shape validation |
| `train.py --train-manifest/--val-manifest/--manifest-base-dir` | `IMPLEMENTED BUT NOT TESTED` | Parser/flags verified; no real training run executed |
| `evaluate.py --test-manifest/--manifest-base-dir` | `IMPLEMENTED AND TESTED` | Synthetic manifest evaluation with `best_model.pth` |
| Governance-gated sample eligibility | `IMPLEMENTED AND TESTED` | Synthetic governance tests |
| Research protocol builders | `IMPLEMENTED AND TESTED` | Synthetic split/pair-integrity tests |
| Real-data training | `BLOCKED` | No authorised real dataset, labels, consent or holdout |
| Audio model | `NOT IMPLEMENTED` | Out of Phase 2 scope |
| Video temporal model | `NOT IMPLEMENTED` | Out of Phase 2 scope |
| Multimodal fusion | `NOT IMPLEMENTED` | Out of Phase 2 scope |

---

## 2. Data path

```
validated JSONL manifest
  -> governance eligible ids
  -> research split protocol
  -> ManifestImageDataset(records, base_dir, verify_hash=True)
  -> existing EfficientNet-B0 image pipeline
```

Labels come only from manifest records. The loader skips non-image records,
rejects `UNKNOWN` labels, verifies file existence and optionally verifies
SHA-256 hashes. It never infers labels from paths or folder names.

---

## 3. What was intentionally not done

- No optimizer step or training epoch was run in Phase 2.
- No checkpoint was written, replaced or deleted.
- No learning rate, batch size, threshold or loss function was tuned.
- No accuracy or other performance metric was produced for a research claim.
- No audio, video-temporal or multimodal architecture was added.

Synthetic training tests already present from Phase 0/Phase 1 write only to
temporary pytest paths; they never touch the repository checkpoints.

---

## 4. Readiness checks

```bash
python -m data_engineering.cli training-readiness
python -m data_engineering.cli training-readiness \
  --manifest examples/synthetic_manifest.jsonl \
  --output /tmp/opencode/phase2_training_readiness.json \
  --force
```

The report includes a checkpoint SHA-256 snapshot. Phase 2 does not modify
those files.

For a real dataset, first run:

```bash
python -m data_engineering.cli governance \
  --manifest /path/to/manifest.jsonl \
  --base-dir /path/to/dataset \
  --json-report /path/to/governance.json \
  --force

python -m data_engineering.cli research-report \
  --manifest /path/to/manifest.jsonl \
  --base-dir /path/to/dataset \
  --output /path/to/research_readiness.json \
  --force
```

Only after those reports are unblocked may a separate approved training run be
considered.

---

## 5. Existing Phase 0 commands (unchanged)

```bash
python train.py \
  --train-dir data/train \
  --val-dir data/val \
  --epochs 10 \
  --batch-size 16 \
  --lr 1e-4 \
  --seed 42 \
  --init-from best_model.pth
```

Manifest-aware flags exist but are not a Phase 2 training recommendation:

```bash
python train.py \
  --train-manifest /path/to/train_manifest.jsonl \
  --val-manifest /path/to/val_manifest.jsonl \
  --manifest-base-dir /path/to/dataset \
  --checkpoint /path/to/new_checkpoint.pth
```

Any future checkpoint must use a new path. Replacing an existing destination
requires an explicit flag and creates a backup; the default checkpoints remain
untouched.

---

## 6. Blockers

Exact blocker from `training_readiness_report`:

> No real labelled held-out dataset is present; training was not run in Phase 2.

Additional registry blockers are dataset-specific and listed in
`docs/PHASE_2_IMPLEMENTATION_REPORT.md` and
`docs/DATASET_ACQUISITION_GUIDE.md`.

---

## 7. Test evidence

`tests/test_phase2.py` verifies:

- manifest-loader input checks pass on synthetic fixtures
- the training readiness report labels real training `BLOCKED`
- audio, video-temporal and multimodal model components are
  `NOT IMPLEMENTED`
- checkpoint hashes are unchanged by readiness reporting
- a DataLoader can yield a batch from `ManifestImageDataset` without any
  optimization step

No test uses real dataset material and no test writes to `best_model.pth` or
`training/model.pth`.
