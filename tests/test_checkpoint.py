import torch

from core.checkpoint import (
    CheckpointError,
    inspect_checkpoint,
    load_model_checkpoint,
    save_checkpoint,
)
from core.model import DeepfakeModel


def test_shipped_checkpoint_is_strictly_compatible():
    model = DeepfakeModel(pretrained=False)
    loaded = load_model_checkpoint(model, path="best_model.pth", device=torch.device("cpu"))

    assert loaded.inspection.compatible
    assert loaded.checkpoint_path.name == "best_model.pth"
    assert any("classifier shape" in item for item in loaded.inspection.diagnostics)


def test_incompatible_checkpoint_has_clear_diagnostic():
    report = inspect_checkpoint("training/model.pth", model=DeepfakeModel(pretrained=False))

    assert not report.compatible
    assert any("Unsafe or unsupported checkpoint" in item for item in report.diagnostics)


def test_save_checkpoint_refuses_overwrite_and_creates_backup(tmp_path):
    destination = tmp_path / "checkpoint.pth"
    metadata = {"architecture": "EfficientNet-B0", "epoch": 1}
    model = DeepfakeModel(pretrained=False)

    first, backup = save_checkpoint(destination, model, metadata)
    assert first == destination
    assert backup is None

    try:
        save_checkpoint(destination, model, metadata)
    except FileExistsError:
        pass
    else:
        raise AssertionError("save_checkpoint must refuse to overwrite by default")

    second, backup = save_checkpoint(destination, model, metadata, overwrite=True)
    assert second == destination
    assert backup is not None and backup.exists()
    assert backup.read_bytes() == first.read_bytes()

    report = inspect_checkpoint(destination, model=DeepfakeModel(pretrained=False))
    assert report.compatible
