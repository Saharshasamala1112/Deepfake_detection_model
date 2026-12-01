"""Deterministic, leakage-aware train/validation/test splitting.

Splitting is group-aware by default. If required group metadata is absent the
operation is blocked unless the caller explicitly opts into a weaker policy.
Duplicate hashes are always treated as a single indivisible unit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .manifest import SENTINELS, validate_records

SPLIT_NAMES = ("train", "val", "test")
GROUP_POLICIES = ("identity", "speaker", "source_video", "split_group", "none")
LABELS_FOR_STRATIFICATION = ("real", "fake")


class SplitError(ValueError):
    """Raised when a leakage-safe split cannot be produced."""


def find_duplicate_hashes(records: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Return hashes that occur in more than one record."""

    by_hash: dict[str, list[str]] = {}
    for record in records:
        file_hash = record.get("file_hash")
        if isinstance(file_hash, str) and file_hash not in SENTINELS:
            by_hash.setdefault(file_hash, []).append(str(record["sample_id"]))
    return {key: value for key, value in by_hash.items() if len(value) > 1}


def source_video_id(record: Mapping[str, Any]) -> str:
    """Return an explicit source-video token from metadata or provenance."""

    metadata = record.get("metadata", {})
    if isinstance(metadata, Mapping):
        for key in ("source_video_id", "source_video", "video_id"):
            value = metadata.get(key)
            if isinstance(value, str) and value and value not in SENTINELS:
                return value
    return str(record.get("original_source_id", "UNKNOWN"))


def group_value(record: Mapping[str, Any], policy: str) -> str:
    """Resolve the leakage group key for a record."""

    if policy == "identity":
        return str(record.get("identity_id", "UNKNOWN"))
    if policy == "speaker":
        return str(record.get("speaker_id", "UNKNOWN"))
    if policy == "source_video":
        return source_video_id(record)
    if policy == "split_group":
        return str(record.get("split_group", "UNKNOWN"))
    if policy == "none":
        return str(record["sample_id"])
    raise SplitError(f"Unknown group policy: {policy}")


def overlap_field_for_policy(policy: str) -> Optional[str]:
    """Map a split policy to the overlap field checked after assignment."""

    return {
        "identity": "identity_id",
        "speaker": "speaker_id",
        "source_video": "source_video_id",
        "split_group": "split_group",
    }.get(policy)


def _stable_unit_key(sample_ids: Iterable[str]) -> str:
    payload = json.dumps(sorted(sample_ids), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def class_distribution(
    splits: Mapping[str, Iterable[Mapping[str, Any]]]
) -> dict[str, dict[str, int]]:
    """Count real/fake/unknown labels per split."""

    result: dict[str, dict[str, int]] = {}
    for name, records in splits.items():
        counts = {"real": 0, "fake": 0, "unknown": 0, "total": 0}
        for record in records:
            counts["total"] += 1
            label = record.get("label")
            if label == "real":
                counts["real"] += 1
            elif label == "fake":
                counts["fake"] += 1
            else:
                counts["unknown"] += 1
        result[name] = counts
    return result


def detect_split_overlaps(
    splits: Mapping[str, Iterable[Mapping[str, Any]]]
) -> list[dict[str, Any]]:
    """Find opaque IDs or hashes appearing in more than one split."""

    fields = {
        "identity_id": lambda record: record.get("identity_id"),
        "speaker_id": lambda record: record.get("speaker_id"),
        "source_video_id": source_video_id,
        "split_group": lambda record: record.get("split_group"),
        "file_hash": lambda record: record.get("file_hash"),
    }
    warnings: list[dict[str, Any]] = []
    for field_name, extractor in fields.items():
        by_value: dict[str, set[str]] = {}
        for split_name, records in splits.items():
            for record in records:
                value = extractor(record)
                if isinstance(value, str) and value and value not in SENTINELS:
                    by_value.setdefault(value, set()).add(split_name)
        for value, names in sorted(by_value.items()):
            if len(names) > 1:
                warnings.append(
                    {
                        "field": field_name,
                        "value": value,
                        "splits": sorted(names),
                        "message": (
                            f"{field_name} {value} appears in multiple splits: "
                            + ", ".join(sorted(names))
                        ),
                    }
                )
    return warnings


@dataclass
class SplitPlan:
    """Split records plus the machine-readable provenance report."""

    splits: dict[str, list[dict[str, Any]]]
    report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "report": self.report,
            "sample_ids": {
                name: [str(record["sample_id"]) for record in records]
                for name, records in self.splits.items()
            },
        }


def split_manifest(
    records: Iterable[Mapping[str, Any]],
    *,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    group_policy: str = "identity",
    allow_unknown_groups: bool = False,
) -> SplitPlan:
    """Create a reproducible group-aware split."""

    if group_policy not in GROUP_POLICIES:
        raise SplitError(
            f"Unknown group_policy {group_policy!r}; expected one of {GROUP_POLICIES}"
        )
    if len(ratios) != 3 or any(ratio <= 0 for ratio in ratios):
        raise SplitError("ratios must contain three positive values: train, val, test")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise SplitError(f"ratios must sum to 1.0, got {sum(ratios)}")

    normalized = validate_records(records)
    if not normalized:
        raise SplitError("Cannot split an empty manifest")

    duplicates = find_duplicate_hashes(normalized)
    unknown_labels = [
        str(record["sample_id"]) for record in normalized if record["label"] == "UNKNOWN"
    ]
    if unknown_labels:
        raise SplitError(
            "UNKNOWN labels cannot be split for training/evaluation; "
            f"affected samples: {unknown_labels[:10]}"
        )

    missing_hashes = [
        str(record["sample_id"])
        for record in normalized
        if record["file_hash"] in SENTINELS
    ]
    if missing_hashes:
        raise SplitError(
            "Leakage-safe splitting requires SHA-256 hashes; missing for: "
            f"{missing_hashes[:10]}"
        )

    warnings: list[str] = []
    if duplicates:
        warnings.append(
            f"{len(duplicates)} duplicate hash groups were kept indivisible across splits"
        )
    if group_policy == "none":
        warnings.append(
            "group_policy=none was explicitly requested: only hash duplicates are "
            "protected; identity/speaker/source leakage is NOT prevented"
        )

    by_id: dict[str, dict[str, Any]] = {}
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    unknown_groups: list[str] = []
    for record in normalized:
        sample_id = str(record["sample_id"])
        by_id[sample_id] = record
        sample_node = f"sample:{sample_id}"
        union(sample_node, sample_node)

        value = group_value(record, group_policy)
        if value in SENTINELS:
            if not allow_unknown_groups:
                raise SplitError(
                    f"group_policy={group_policy} requires explicit group metadata; "
                    f"sample {sample_id} has {value}. Use allow_unknown_groups=True "
                    "only when sample-level splitting is explicitly accepted."
                )
            unknown_groups.append(sample_id)
            group_node = f"unknown_group:{sample_id}"
        else:
            group_node = f"group:{group_policy}:{value}"
        union(group_node, sample_node)
        union(f"hash:{record['file_hash']}", sample_node)

    units: dict[str, list[str]] = {}
    for sample_id in by_id:
        units.setdefault(find(f"sample:{sample_id}"), []).append(sample_id)

    unit_info: list[dict[str, Any]] = []
    for sample_ids in units.values():
        sample_ids.sort()
        counts = {
            label: sum(1 for sid in sample_ids if by_id[sid]["label"] == label)
            for label in LABELS_FOR_STRATIFICATION
        }
        unit_info.append(
            {
                "sample_ids": sample_ids,
                "counts": counts,
                "size": len(sample_ids),
                "key": _stable_unit_key(sample_ids),
            }
        )
    unit_info.sort(key=lambda unit: (-unit["size"], unit["key"]))

    total_labels = {
        label: sum(1 for record in normalized if record["label"] == label)
        for label in LABELS_FOR_STRATIFICATION
    }
    targets: dict[str, dict[str, float]] = {
        name: {
            label: ratio * total_labels[label] for label in LABELS_FOR_STRATIFICATION
        }
        for name, ratio in zip(SPLIT_NAMES, ratios)
    }
    assigned: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    assigned_counts: dict[str, dict[str, int]] = {
        name: {label: 0 for label in LABELS_FOR_STRATIFICATION} for name in SPLIT_NAMES
    }

    for unit in unit_info:
        best_split: Optional[str] = None
        best_score: Optional[tuple[float, int]] = None
        for order, name in enumerate(SPLIT_NAMES):
            projected_counts = {
                label: assigned_counts[name][label] + unit["counts"][label]
                for label in LABELS_FOR_STRATIFICATION
            }
            penalty = 0.0
            for label in LABELS_FOR_STRATIFICATION:
                target = targets[name][label]
                penalty += abs(projected_counts[label] - target) / max(target, 1.0)
            score = (penalty, order)
            if best_score is None or score < best_score:
                best_score = score
                best_split = name
        assert best_split is not None
        assigned[best_split].extend(unit["sample_ids"])
        for label in LABELS_FOR_STRATIFICATION:
            assigned_counts[best_split][label] += unit["counts"][label]

    if any(not assigned[name] for name in SPLIT_NAMES):
        raise SplitError(
            "A split is empty; provide more independent groups or change ratios. "
            "No split was written."
        )

    splits = {
        name: [by_id[sample_id] for sample_id in assigned[name]] for name in SPLIT_NAMES
    }
    overlaps = detect_split_overlaps(splits)
    policy_field = overlap_field_for_policy(group_policy)
    hard_fields = {field for field in (policy_field, "file_hash") if field is not None}
    hard_overlaps = [
        warning for warning in overlaps if warning["field"] in hard_fields
    ]
    if hard_overlaps:
        raise SplitError(
            "Leakage check failed after assignment: "
            + "; ".join(warning["message"] for warning in hard_overlaps[:5])
        )

    report = {
        "status": "completed",
        "seed": seed,
        "ratios": dict(zip(SPLIT_NAMES, ratios)),
        "group_policy": group_policy,
        "allow_unknown_groups": allow_unknown_groups,
        "total_samples": len(normalized),
        "independent_units": len(unit_info),
        "class_distribution": class_distribution(splits),
        "duplicate_hashes": duplicates,
        "unknown_group_samples": unknown_groups,
        "overlap_warnings": overlaps,
        "warnings": warnings,
        "policy_note": (
            "Group values must be opaque identifiers. Source-video IDs are read "
            "from metadata.source_video_id/source_video/video_id, falling back "
            "to explicit original_source_id."
        ),
    }
    return SplitPlan(splits=splits, report=report)


def write_split_manifest(
    plan: SplitPlan, output_dir: Path, *, overwrite: bool = False
) -> dict[str, Path]:
    """Write split manifests as JSONL; existing files are protected by default."""

    from .manifest import write_manifest

    destination = Path(output_dir).expanduser()
    paths: dict[str, Path] = {}
    for name, records in plan.splits.items():
        path = destination / f"{name}_manifest.jsonl"
        paths[name] = write_manifest(records, path, overwrite=overwrite)
    report_path = destination / "split_report.json"
    if report_path.exists() and not overwrite:
        raise FileExistsError(
            f"Split report already exists: {report_path}. Use --force to replace it."
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(plan.report, indent=2, sort_keys=True), encoding="utf-8"
    )
    paths["report"] = report_path
    return paths


__all__ = [
    "GROUP_POLICIES",
    "SPLIT_NAMES",
    "SplitError",
    "SplitPlan",
    "class_distribution",
    "detect_split_overlaps",
    "find_duplicate_hashes",
    "group_value",
    "source_video_id",
    "split_manifest",
    "write_split_manifest",
]
