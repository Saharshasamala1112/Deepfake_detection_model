# Visual experiment root

This directory is the root for new Phase 3C experiment artifacts. It is intentionally empty: **no real-data experiment has been run and no research result is stored here.**

`core.experiments.VisualExperimentRunner` creates one subdirectory per experiment:

```text
experiments/visual/<experiment_id>/
├── config.json
├── gate_report.json
├── split_reference.json
├── dataset_reference.json
├── training_config.json
├── training_outcome.json
├── training_history.jsonl
├── training_summary.json
├── checkpoint_best.pth
├── checkpoint_metadata.json
├── evaluation_val.json
├── evaluation_test.json
├── error_analysis.json
└── result.json
```

Existing artifacts are never overwritten. Protected Phase 0 checkpoints (`best_model.pth`, `training/model.pth`) are never valid destinations. See `docs/PHASE_3C_EXPERIMENT_PROTOCOL.md` before running anything.
