"""Image datasets for Phase 0 folders and Phase 1 validated manifests."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import cv2
from torch.utils.data import Dataset

from data_engineering.manifest import (
    compute_file_hash,
    resolve_file_path,
    validate_records,
)

from .preprocessing import build_eval_transform

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
LABEL_BY_CATEGORY = {"real": 0, "fake": 1}


class DeepfakeDataset(Dataset):
    """Read images from ``root_dir/real`` and ``root_dir/fake``.

    This is intentionally a Phase 0 compatibility loader. It does not create
    splits, enforce identity separation or provide dataset provenance.
    """

    def __init__(self, root_dir, transform=None) -> None:
        root = Path(root_dir).expanduser()
        self.root_dir = root
        self.transform = transform or build_eval_transform()
        self.samples: list[tuple[Path, int]] = []

        missing = [
            str(root / category)
            for category in LABEL_BY_CATEGORY
            if not (root / category).is_dir()
        ]
        if missing:
            raise FileNotFoundError(f"Required dataset folders missing: {missing}")

        for category, label in LABEL_BY_CATEGORY.items():
            folder = root / category
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    self.samples.append((path, label))

        if not self.samples:
            raise ValueError(f"No supported images found in {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Failed to read image: {path}")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"Expected a 3-channel image at {path}, got {image_bgr.shape}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = self.transform(image_rgb)
        return image, label

    def class_counts(self) -> dict[str, int]:
        counts = Counter(label for _, label in self.samples)
        return {
            "real": int(counts.get(0, 0)),
            "fake": int(counts.get(1, 0)),
        }


class ManifestImageDataset(Dataset):
    """Read images from validated Phase 1 manifest records.

    Labels come from the manifest only. This class does not infer labels,
    consent, language, identity or speaker information from paths or files.
    """

    def __init__(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        base_dir: Optional[Path] = None,
        transform=None,
        verify_hash: bool = False,
    ) -> None:
        self.transform = transform or build_eval_transform()
        self.base_dir = Path(base_dir).expanduser() if base_dir is not None else None
        self.samples: list[tuple[Path, int, str]] = []
        self.metadata: list[dict[str, Any]] = []
        missing: list[str] = []
        invalid_labels: list[str] = []
        hash_mismatches: list[str] = []

        for record in validate_records(records):
            sample_id = str(record["sample_id"])
            if record["modality"] != "image":
                continue
            if record["label"] not in LABEL_BY_CATEGORY:
                invalid_labels.append(sample_id)
                continue

            path = resolve_file_path(record, self.base_dir)
            if not path.is_file():
                missing.append(sample_id)
                continue
            if verify_hash and record["file_hash"] not in {"UNKNOWN", "UNAVAILABLE"}:
                if compute_file_hash(path) != record["file_hash"]:
                    hash_mismatches.append(sample_id)
                    continue

            self.samples.append((path, LABEL_BY_CATEGORY[record["label"]], sample_id))
            self.metadata.append(dict(record))

        errors: list[str] = []
        if missing:
            errors.append(f"missing files: {missing[:10]}")
        if invalid_labels:
            errors.append(f"non-real/fake labels: {invalid_labels[:10]}")
        if hash_mismatches:
            errors.append(f"hash mismatches: {hash_mismatches[:10]}")
        if errors:
            raise ValueError("ManifestImageDataset rejected records: " + "; ".join(errors))
        if not self.samples:
            raise ValueError("ManifestImageDataset received no usable image records")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label, sample_id = self.samples[index]
        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Failed to read image for {sample_id}: {path}")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel image for {sample_id}, got {image_bgr.shape}"
            )

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = self.transform(image_rgb)
        return image, label

    def class_counts(self) -> dict[str, int]:
        counts = Counter(label for _, label, _ in self.samples)
        return {
            "real": int(counts.get(0, 0)),
            "fake": int(counts.get(1, 0)),
        }


__all__ = [
    "DeepfakeDataset",
    "IMAGE_EXTENSIONS",
    "LABEL_BY_CATEGORY",
    "ManifestImageDataset",
]
