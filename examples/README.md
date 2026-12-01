# Synthetic Phase 1 fixtures

`synthetic_manifest.jsonl` and `synthetic_files/` are generated locally for
software verification only.

- 12 flat-colour PNG fixtures.
- 6 synthetic identity/source groups.
- Explicit real/fake labels from the fixture generator, not content analysis.
- `dataset_source=SYNTHETIC_TEST_FIXTURE`.
- `consent_status=NOT_APPLICABLE`.
- No real recordings, people, voices or deepfakes are represented.

Example commands:

```bash
python -m data_engineering.cli validate --manifest examples/synthetic_manifest.jsonl --check-files
python -m data_engineering.cli audit --manifest examples/synthetic_manifest.jsonl
python -m data_engineering.cli split --manifest examples/synthetic_manifest.jsonl --output-dir /tmp/indicdeepguard_example_splits --group-policy identity
```

These fixtures validate tooling behavior only. They are not training or
evaluation data and must not be used to report detection performance.
