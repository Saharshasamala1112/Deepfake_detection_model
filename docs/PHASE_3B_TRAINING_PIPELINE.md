# IndicDeepGuard Phase 3B — Training Pipeline

**Status:** `IMPLEMENTED AND TESTED` for software infrastructure; any real-data run `BLOCKED`.

This document describes the gated training infrastructure added in Phase 3B. It is not a record of a completed training experiment and contains no accuracy or research result. Only the permitted implementation statuses are used: `IMPLEMENTED AND TESTED`, `IMPLEMENTED BUT NOT TESTED`, `PARTIALLY IMPLEMENTED`, `BLOCKED`, `NOT IMPLEMENTED`.

---

## 1. Design principle

Training is deliberately treated as a privileged operation. Two independent gates must both pass before a single optimizer step runs:

1. a documented dataset gate describing authorization, licence, consent, provenance, labels, leakage checks and a protected holdout;
2. a scoped, explicit human `TrainingAuthorization` whose ID matches the experiment config.

Neither gate may be satisfied by the 12 synthetic Phase 1 PNG fixtures. A separate check rejects `synthetic_fixture_only=True`. The default config has `explicit_training_approval=False`, so any accidental construction is blocked.

---

## 2. Experiment configuration

**Status: `IMPLEMENTED AND TESTED`**

`core/training/config.py` defines the frozen `TrainingConfig`:

| Field group | Fields |
|---|---|
| Identity | `experiment_id`, `model_id`, `model_version` |
| Reproducibility | `seed`, `device`, `num_workers` |
| Optimization | `epochs`, `batch_size`, `learning_rate`, `weight_decay`, `optimizer`, `scheduler`, `scheduler_factor`, `scheduler_patience`, `step_size` |
| Selection | `validation_metric`, `validation_metric_mode`, `patience`, `threshold` |
| Imbalance | `class_imbalance` (`none` or `balanced`) |
| Artifacts | `checkpoint_path`, `history_path`, `summary_path` |
| Approval | `explicit_training_approval`, `approval_id` |

Validation rejects empty identities, non-positive epochs/batch size, unsupported optimizers (`adam`, `adamw`, `sgd`), unsupported schedulers (`none`, `reduce_lr_on_plateau`, `cosine`, `step`), invalid validation metrics (`val_loss`, `val_accuracy`, `val_f1_score`, `val_roc_auc`), bad metric modes, invalid thresholds and unknown keys from `from_mapping`. The config is serializable with `to_dict()`.

The default paths point to `checkpoints/phase3b_*`, never to a protected Phase 0 artifact.

---

## 3. Dataset and approval gates

**Status: `IMPLEMENTED AND TESTED`; real data `BLOCKED`**

`check_dataset_gate(values)` requires all of:

- `authorized_local_dataset`, `dataset_identity`, `dataset_version`, `licence_verified`, `permitted_use`, `consent_documented`, `provenance_documented`, `explicit_labels`, `manipulation_labels_traceable`, `identity_source_disjoint_splits`, `duplicate_leakage_checks_pass`, `held_out_test_protected`.

Missing or false fields produce a `BLOCKED` report with a sorted blocker list. Passing the gate records documentation checks only; it does not establish accuracy or research validity.

`TrainingAuthorization` requires `approved=True`, a non-empty `approval_id`, `approved_by`, an ISO-8601 `timestamp_utc`, and a `scope` containing the experiment ID or model ID. `blockers_for(config)` returns explicit reasons for unapproved, mismatched or out-of-scope authorizations.

On the current checkout, no authorised real dataset, accepted terms, consent record, annotation provenance or protected labelled holdout exists. Real-data training therefore remains `BLOCKED`.

---

## 4. Reproducible run mechanics

**Status: `IMPLEMENTED AND TESTED`**

`core/training/trainer.py` implements `VisualTrainer.fit()`:

- `set_seed(seed)` seeds Python, NumPy, PyTorch CPU and CUDA RNGs and makes cuDNN deterministic; `make_generator(seed)` provides a seeded DataLoader generator.
- `select_device` supports `auto`, `cpu` and `cuda`; explicitly requesting unavailable CUDA is blocked.
- `BCEWithLogitsLoss` is used on the one-logit output. `class_imbalance="balanced"` computes `pos_weight` from `train_dataset.class_counts()` and blocks if a class is absent.
- Optimizer, scheduler and AMP settings come strictly from the validated config. The validation scheduler receives the configured metric score when using `reduce_lr_on_plateau`.
- Train and validation passes are separated: gradients are enabled only in training, validation uses inference mode, and the model is restored to its original training state afterwards.
- Best-metric selection honors `validation_metric_mode` (`min` or `max`) and `patience`; the best epoch is checkpointed.
- One JSON line per epoch is appended to `history_path`, and a deterministic JSON summary is written once to `summary_path`.

When gates fail, `fit()` returns `TrainingOutcome(status="BLOCKED", reasons=..., history=())` and writes no checkpoint, history or summary. No optimizer step occurs.

---

## 5. Checkpoint safety

**Status: `IMPLEMENTED AND TESTED`**

`core/training/checkpointing.py` enforces:

- `assert_writable_checkpoint_path` refuses `best_model.pth` and `training/model.pth` as destinations;
- `save_experiment_checkpoint` writes a JSON-safe metadata payload with `format_version=2`, the architecture/model identity, and a strict state dict, using a temporary file plus atomic rename;
- an existing destination is refused unless `overwrite=True`, in which case a timestamped backup is copied first;
- `load_visual_checkpoint` uses `inspect_checkpoint(..., model=model)` (safe `weights_only=True`), requires strict compatibility, optionally checks the architecture, flattens nested metadata and loads with `strict=True`.

Protected artifact hashes were verified before and after Phase 3B and did not change.

---

## 6. Supported and unsupported components

| Component | Status |
|---|---|
| Config validation and serialization | `IMPLEMENTED AND TESTED` |
| Seed/device control | `IMPLEMENTED AND TESTED` |
| Dataset/approval gates | `IMPLEMENTED AND TESTED` |
| Optimizer/scheduler/imbalance plumbing | `IMPLEMENTED AND TESTED` |
| History, best-metric selection and summary | `IMPLEMENTED AND TESTED` |
| Safe new checkpoints and strict reload | `IMPLEMENTED AND TESTED` |
| Real authorised dataset run | `BLOCKED` — no authorised data or approval exists |
| Research-validated trained visual model | `NOT IMPLEMENTED` |

---

## 7. Verification and boundaries

The trainer was verified only with deterministic in-memory synthetic tensors, explicitly scoped software-test gate evidence, and temporary artifact paths. That run verifies bookkeeping and safeness; it is **not** a training result and implies no accuracy. See `docs/PHASE_3B_IMPLEMENTATION_REPORT.md` for exact commands and results.
