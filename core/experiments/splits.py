"""Explicit, group-disjoint split references for visual experiments.

This module reads split assignments that were produced by the Phase 2 tooling.
It never creates or modifies a split and never infers group membership.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import GROUP_POLICIES

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
SENTINEL_GROUPS = frozenset({"UNKNOWN", "UNAVAILABLE", "NOT_APPLICABLE", ""})


def _validate_ids(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of sample ids")
    ids = tuple(str(item) for item in value)
    if not ids:
        raise ValueError(f"{name} must not be empty")
    if any(not _ID_RE.fullmatch(item) for item in ids):
        raise ValueError(f"{name} contains an invalid opaque sample id")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name} contains duplicate sample ids")
    return ids


@dataclass(frozen=True)
class ExperimentSplitSet:
    """Frozen reference to an externally generated, leakage-safe split."""

    split_id: str
    seed: int
    group_policy: str
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    sample_groups: dict[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.split_id, str) or not _ID_RE.fullmatch(self.split_id):
            raise ValueError("split_id must be an opaque identifier token")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.group_policy not in GROUP_POLICIES:
            raise ValueError("group_policy must be an explicit non-none policy")
        if not isinstance(self.sample_groups, Mapping):
            raise ValueError("sample_groups must be a mapping")

        train = _validate_ids(self.train_ids, "train_ids")
        val = _validate_ids(self.val_ids, "val_ids")
        test = _validate_ids(self.test_ids, "test_ids")
        all_ids = set(train) | set(val) | set(test)
        overlaps = [
            ",".join(sorted(set(left) & set(right)))
            for left_name, left, right_name, right in (
                ("train", train, "val", val),
                ("train", train, "test", test),
                ("val", val, "test", test),
            )
            if set(left) & set(right)
        ]
        if overlaps:
            raise ValueError("split id overlap detected: " + "; ".join(overlaps))

        groups: dict[str, str] = {}
        for sample_id, group in self.sample_groups.items():
            if not isinstance(sample_id, str) or not _ID_RE.fullmatch(sample_id):
                raise ValueError("sample_groups contains an invalid sample id")
            if not isinstance(group, str) or group.strip() in SENTINEL_GROUPS:
                raise ValueError(
                    "sample_groups requires explicit opaque group tokens; "
                    "sentinel and empty group values are not permitted"
                )
            groups[str(sample_id)] = group
        missing_groups = sorted(all_ids - set(groups))
        if missing_groups:
            raise ValueError(
                "group metadata is missing for split samples: "
                + ", ".join(missing_groups[:8])
            )

        split_groups = {
            name: {groups[sample_id] for sample_id in ids}
            for name, ids in (("train", train), ("val", val), ("test", test))
        }
        group_overlaps = [
            f"{left}/{right}: " + ",".join(sorted(split_groups[left] & split_groups[right]))
            for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
            if split_groups[left] & split_groups[right]
        ]
        if group_overlaps:
            raise ValueError("group leakage across splits: " + "; ".join(group_overlaps))

        object.__setattr__(self, "train_ids", train)
        object.__setattr__(self, "val_ids", val)
        object.__setattr__(self, "test_ids", test)
        object.__setattr__(self, "sample_groups", groups)

    @property
    def all_ids(self) -> tuple[str, ...]:
        return tuple(self.train_ids) + tuple(self.val_ids) + tuple(self.test_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "split_id": self.split_id,
            "seed": self.seed,
            "group_policy": self.group_policy,
            "train_ids": list(self.train_ids),
            "val_ids": list(self.val_ids),
            "test_ids": list(self.test_ids),
            "sample_groups": dict(sorted(self.sample_groups.items())),
            "claim_boundary": (
                "This is a caller-supplied split reference. Group disjointness is "
                "checked here; dataset governance and label validity are checked "
                "separately before an experiment may run."
            ),
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "ExperimentSplitSet":
        if not isinstance(values, Mapping):
            raise ValueError("ExperimentSplitSet.from_mapping expects a mapping")
        required = {
            "split_id",
            "seed",
            "group_policy",
            "train_ids",
            "val_ids",
            "test_ids",
            "sample_groups",
        }
        missing = sorted(required - set(values))
        if missing:
            raise ValueError("split reference missing fields: " + ", ".join(missing))
        return cls(**{name: values[name] for name in required})


def load_split_set(path: str | Path) -> ExperimentSplitSet:
    """Load a split reference from JSON without modifying it."""

    location = Path(path).expanduser()
    if not location.is_file():
        raise FileNotFoundError(f"Split reference not found: {location}")
    try:
        payload = json.loads(location.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid split reference JSON in {location}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("Split reference must be a JSON object")
    try:
        return ExperimentSplitSet.from_mapping(payload)
    except ValueError as exc:
        raise ValueError(f"Invalid split reference in {location}: {exc}") from exc


__all__ = ["SENTINEL_GROUPS", "ExperimentSplitSet", "load_split_set"]
