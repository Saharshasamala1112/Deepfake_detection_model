"""Software-only smoke checks for the training/evaluation entry points."""

from __future__ import annotations

from data_engineering.manifest import write_manifest


def test_training_then_evaluation_on_synthetic_folders(tiny_dataset, tmp_path):
    from evaluate import main as evaluate_main
    from train import main as train_main

    checkpoint = tmp_path / "trained_checkpoint.pth"
    history = tmp_path / "history.jsonl"
    report = tmp_path / "report.json"

    train_code = train_main(
        [
            "--train-dir", str(tiny_dataset / "train"),
            "--val-dir", str(tiny_dataset / "val"),
            "--epochs", "1",
            "--batch-size", "1",
            "--init-from", "best_model.pth",
            "--checkpoint", str(checkpoint),
            "--history-file", str(history),
        ]
    )
    assert train_code == 0
    assert checkpoint.is_file()
    assert history.is_file()

    eval_code = evaluate_main(
        [
            "--data-dir", str(tiny_dataset / "test"),
            "--checkpoint", str(checkpoint),
            "--batch-size", "1",
            "--report", str(report),
        ]
    )
    assert eval_code == 0
    assert report.is_file()


def test_evaluation_is_blocked_without_real_test_folders(tmp_path, capsys):
    from evaluate import main as evaluate_main

    code = evaluate_main(["--data-dir", str(tmp_path / "missing")])
    assert code == 2
    assert "BLOCKED" in capsys.readouterr().err


def test_evaluation_accepts_validated_manifest(synthetic_manifest, tmp_path):
    from evaluate import main as evaluate_main

    base, records = synthetic_manifest
    manifest = write_manifest(records, tmp_path / "test_manifest.jsonl")
    report = tmp_path / "manifest_report.json"

    code = evaluate_main(
        [
            "--test-manifest", str(manifest),
            "--manifest-base-dir", str(base),
            "--checkpoint", "best_model.pth",
            "--batch-size", "1",
            "--report", str(report),
        ]
    )
    assert code == 0
    assert report.is_file()


def test_training_parser_accepts_manifest_flags():
    from train import parse_args

    args = parse_args(
        ["--train-manifest", "train.jsonl", "--val-manifest", "val.jsonl"]
    )
    assert args.train_manifest == "train.jsonl"
    assert args.val_manifest == "val.jsonl"
