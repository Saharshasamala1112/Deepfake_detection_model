"""Shared pytest fixtures for Phase 0 software tests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest


# Set isolated paths before backend.app is imported by test modules.
os.environ.setdefault(
    "INDICDEEPGUARD_OUTPUT_DIR",
    str(Path(tempfile.gettempdir()) / "indicdeepguard_pytest_outputs"),
)
os.environ.setdefault("INDICDEEPGUARD_FORCE_CPU", "true")


@pytest.fixture(autouse=True)
def _reset_model_cache():
    from pipelines.model_cache import reset_model_cache

    reset_model_cache()
    yield
    reset_model_cache()


@pytest.fixture
def synthetic_image(tmp_path: Path) -> Path:
    """Create a tiny synthetic image for software tests only.

    This is not deepfake training or evaluation data.
    """

    image = np.zeros((96, 128, 3), dtype=np.uint8)
    image[:, :, 0] = 120
    image[:, :, 1] = 80
    image[:, :, 2] = 40
    path = tmp_path / "synthetic_image.png"
    assert cv2.imwrite(str(path), image)
    return path


@pytest.fixture
def tiny_dataset(tmp_path: Path) -> Path:
    """Create balanced synthetic folders for dataset/software tests only."""

    root = tmp_path / "dataset"
    for split in ("train", "val", "test"):
        for label, color in (("real", 70), ("fake", 180)):
            folder = root / split / label
            folder.mkdir(parents=True)
            for index in range(2):
                image = np.full((64, 64, 3), color, dtype=np.uint8)
                assert cv2.imwrite(str(folder / f"{label}_{index}.png"), image)
    return root


@pytest.fixture
def synthetic_manifest(tmp_path: Path) -> tuple[Path, list[dict]]:
    """Create a synthetic manifest with explicit identity/speaker/source groups."""

    from data_engineering.manifest import compute_file_hash, validate_record

    base = tmp_path / "manifest_dataset"
    base.mkdir()
    records: list[dict] = []
    for identity in range(1, 9):
        for label, color, tag in (("real", 60, "REAL"), ("fake", 190, "FAKE")):
            filename = f"{label}_{identity:02d}.png"
            path = base / filename
            image = np.full((48, 48, 3), color + identity * 3, dtype=np.uint8)
            image[:, :, 0] = identity * 15
            assert cv2.imwrite(str(path), image)
            records.append(
                validate_record(
                    {
                        "schema_version": "1.0",
                        "sample_id": f"SYN_I{identity:02d}_{tag}",
                        "file_path": filename,
                        "modality": "image",
                        "label": label,
                        "manipulation_type": (
                            "NOT_APPLICABLE" if label == "real" else "SYNTHETIC_PATTERN"
                        ),
                        "dataset_source": "SYNTHETIC_TEST_FIXTURE",
                        "original_source_id": f"SRC_{identity:02d}",
                        "identity_id": f"ID_SYN_{identity:02d}",
                        "speaker_id": f"SPK_SYN_{identity:02d}",
                        "language": "te",
                        "dialect": "SYNTHETIC",
                        "license": "CC0-1.0-TEST-FIXTURE",
                        "consent_status": "NOT_APPLICABLE",
                        "collection_source": "GENERATED_LOCALLY_FOR_SOFTWARE_TESTS",
                        "split_group": f"ID_SYN_{identity:02d}",
                        "file_hash": compute_file_hash(path),
                        "metadata": {
                            "synthetic": True,
                            "source_video_id": f"VID_SYN_{identity:02d}",
                        },
                    }
                )
            )
    return base, records

