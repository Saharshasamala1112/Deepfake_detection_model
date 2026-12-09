"""Phase 3I leakage-safe annotation grouping and split validation.

This module reuses the Phase 2 group-aware split utilities
(:func:`data_engineering.splitting.detect_split_overlaps` and
:func:`~data_engineering.splitting.find_duplicate_hashes`) over temporal
annotation records. It never constructs a split when required grouping
evidence is absent, and unresolved identity mappings are reported as unknown
rather than treated as distinct identities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

from .manifest import SENTINELS
from .splitting import detect_split_overlaps, find_duplicate_hashes

ANNOTATION_GROUP_POLICIES = ("identity", "source_video", "dataset_origin", "none")

LEAKAGE_SEVERITIES = ("error", "warning")

LEAKAGE_CLAIM_BOUNDARY = (
    "Leakage findings are software checks over declared opaque group tokens. "
    "CLEAN means no declared overlap was detected, not that a dataset is "
    "authorized or that a split is research-valid."
)


class LeakageError(ValueError):
    """Raised when annotation grouping input is structurally invalid."""


@dataclass(frozen=True)
class LeakageFinding:
    severity: str
    code: str
    value: str
    splits: tuple[str, ...]
    message: str

    def __post_init__(self) -> None:
        if self.severity not in LEAKAGE_SEVERITIES:
            raise ValueError(f"unknown leakage severity: {self.severity}")
        for name in ("code", "value", "message"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "value": self.value,
            "splits": list(self.splits),
            "message": self.message,
        }


@dataclass(frozen=True)
class AnnotationLeakageReport:
    status: str
    group_policy: str
    checked_records: int
    findings: tuple[LeakageFinding, ...]
    unknown_identity_annotation_ids: tuple[str, ...]
    dataset_origin_conflicts: tuple[str, ...]
    split_assignment: Mapping[str, tuple[str, ...]]
    unassigned_annotation_ids: tuple[str, ...]
    split_ready: bool

    def __post_init__(self) -> None:
        if self.status not in {"CLEAN", "BLOCKED"}:
            raise ValueError("status must be CLEAN or BLOCKED")

    @property
    def errors(self) -> tuple[LeakageFinding, ...]:
        return tuple(item for item in self.findings if item.severity == "error")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "group_policy": self.group_policy,
            "checked_records": self.checked_records,
            "findings": [item.to_dict() for item in self.findings],
            "unknown_identity_annotation_ids": list(
                self.unknown_identity_annotation_ids
            ),
            "dataset_origin_conflicts": list(self.dataset_origin_conflicts),
            "split_assignment": {
                name: list(ids) for name, ids in self.split_assignment.items()
            },
            "unassigned_annotation_ids": list(self.unassigned_annotation_ids),
            "split_ready": self.split_ready,
            "claim_boundary": LEAKAGE_CLAIM_BOUNDARY,
        }


def _optional_token(value: Any, name: str, annotation_id: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise LeakageError(
            f"annotation {annotation_id}: {name} must be a non-empty string or None"
        )
    if value in SENTINELS:
        return None
    return value


def _records(annotations: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for annotation in annotations:
        if not isinstance(annotation, Mapping):
            raise LeakageError("annotations must be mappings")
        annotation_id = annotation.get("annotation_id")
        if not isinstance(annotation_id, str) or not annotation_id.strip():
            raise LeakageError("every annotation requires a non-empty annotation_id")
        if annotation_id in seen:
            raise LeakageError(f"duplicate annotation_id: {annotation_id}")
        seen.add(annotation_id)
        source_video = annotation.get("source_video_id")
        if not isinstance(source_video, str) or not source_video.strip():
            raise LeakageError(
                f"annotation {annotation_id}: source_video_id is required"
            )
        sha = annotation.get("source_file_sha256")
        if sha is not None and (not isinstance(sha, str) or not sha.strip()):
            raise LeakageError(
                f"annotation {annotation_id}: source_file_sha256 must be a string or None"
            )
        records.append(
            {
                "annotation_id": annotation_id,
                "source_video_id": source_video,
                "source_file_sha256": sha,
                "identity_id": _optional_token(
                    annotation.get("identity_id"), "identity_id", annotation_id
                ),
                "dataset_origin": _optional_token(
                    annotation.get("dataset_origin"), "dataset_origin", annotation_id
                ),
            }
        )
    return records


def _split_records(
    records: Sequence[Mapping[str, Any]],
    splits: Mapping[str, Sequence[str]],
) -> tuple[dict[str, list[dict[str, Any]]], list[LeakageFinding], tuple[str, ...]]:
    by_id = {record["annotation_id"]: record for record in records}
    findings: list[LeakageFinding] = []
    assigned: dict[str, str] = {}
    normalized: dict[str, list[dict[str, Any]]] = {}
    for split_name, ids in splits.items():
        if not isinstance(split_name, str) or not split_name.strip():
            raise LeakageError("split names must be non-empty strings")
        if isinstance(ids, str) or not isinstance(ids, Sequence):
            raise LeakageError(f"split {split_name} must be a sequence of annotation ids")
        normalized[split_name] = []
        for annotation_id in ids:
            if annotation_id not in by_id:
                raise LeakageError(
                    f"split {split_name} references unknown annotation {annotation_id!r}"
                )
            if annotation_id in assigned:
                findings.append(
                    LeakageFinding(
                        "error",
                        "annotation_in_multiple_splits",
                        annotation_id,
                        tuple(sorted({assigned[annotation_id], split_name})),
                        f"annotation {annotation_id} is assigned to more than one split",
                    )
                )
                continue
            assigned[annotation_id] = split_name
            normalized[split_name].append(by_id[annotation_id])
    unassigned = tuple(
        sorted(record["annotation_id"] for record in records if record["annotation_id"] not in assigned)
    )
    return normalized, findings, unassigned


def detect_annotation_leakage(
    annotations: Iterable[Mapping[str, Any]],
    *,
    splits: Optional[Mapping[str, Sequence[str]]] = None,
    group_policy: str = "identity",
    allow_unknown_groups: bool = False,
) -> AnnotationLeakageReport:
    """Check identity/source/hash/dataset-origin leakage across a split plan.

    ``splits`` maps split names to annotation IDs. When it is omitted the
    grouping evidence of the annotations is still audited, but ``split_ready``
    is False because no split was supplied.
    """

    if group_policy not in ANNOTATION_GROUP_POLICIES:
        raise LeakageError(
            f"unknown group_policy {group_policy!r}; expected one of "
            + ", ".join(ANNOTATION_GROUP_POLICIES)
        )
    records = _records(annotations)
    findings: list[LeakageFinding] = []

    unknown_identity = tuple(
        sorted(
            record["annotation_id"]
            for record in records
            if record["identity_id"] is None
        )
    )
    if unknown_identity and group_policy == "identity":
        findings.append(
            LeakageFinding(
                "warning" if allow_unknown_groups else "error",
                "unknown_identity_group",
                "UNKNOWN",
                (),
                (
                    f"{len(unknown_identity)} annotation(s) have no identity group; "
                    "they are unknown, not distinct identities"
                ),
            )
        )

    origin_by_video: dict[str, set[str]] = {}
    origin_by_hash: dict[str, set[str]] = {}
    for record in records:
        if record["dataset_origin"] is not None:
            origin_by_video.setdefault(record["source_video_id"], set()).add(
                record["dataset_origin"]
            )
            if record["source_file_sha256"]:
                origin_by_hash.setdefault(record["source_file_sha256"], set()).add(
                    record["dataset_origin"]
                )
    dataset_origin_conflicts = tuple(
        sorted(
            video
            for video, origins in origin_by_video.items()
            if len(origins) > 1
        )
    )
    for video in dataset_origin_conflicts:
        findings.append(
            LeakageFinding(
                "error",
                "dataset_origin_conflict",
                video,
                (),
                f"source video {video} is declared under multiple dataset origins",
            )
        )
    for sha, origins in sorted(origin_by_hash.items()):
        if len(origins) > 1:
            findings.append(
                LeakageFinding(
                    "error",
                    "cross_dataset_provenance_conflict",
                    sha,
                    (),
                    "one file checksum is declared under multiple dataset origins",
                )
            )

    duplicate_hashes = find_duplicate_hashes(
        [
            {
                "sample_id": record["annotation_id"],
                "file_hash": record["source_file_sha256"] or "UNKNOWN",
            }
            for record in records
        ]
    )
    for sha, ids in sorted(duplicate_hashes.items()):
        findings.append(
            LeakageFinding(
                "warning",
                "duplicate_hash_group",
                sha,
                (),
                f"{len(ids)} annotations share one file checksum; they are one "
                "indivisible leakage unit",
            )
        )

    split_assignment: dict[str, tuple[str, ...]] = {}
    unassigned: tuple[str, ...] = ()
    if splits is None:
        split_ready = False
    else:
        normalized, split_findings, unassigned = _split_records(records, splits)
        findings.extend(split_findings)
        split_assignment = {
            name: tuple(record["annotation_id"] for record in group)
            for name, group in normalized.items()
        }
        pseudo = {
            name: [
                {
                    "sample_id": record["annotation_id"],
                    "file_hash": record["source_file_sha256"] or "UNKNOWN",
                    "identity_id": record["identity_id"] or "UNKNOWN",
                    "metadata": {"source_video_id": record["source_video_id"]},
                }
                for record in group
            ]
            for name, group in normalized.items()
        }
        for warning in detect_split_overlaps(pseudo):
            field = warning["field"]
            code = {
                "identity_id": "identity_across_splits",
                "source_video_id": "source_video_across_splits",
                "file_hash": "duplicate_hash_across_splits",
                "split_group": "split_group_across_splits",
            }.get(field, "group_across_splits")
            findings.append(
                LeakageFinding(
                    "error" if field in {"identity_id", "source_video_id", "file_hash"} else "warning",
                    code,
                    str(warning["value"]),
                    tuple(warning["splits"]),
                    str(warning["message"]),
                )
            )
        split_ready = not any(
            finding.severity == "error" for finding in findings
        ) and not unassigned

    status = (
        "BLOCKED"
        if any(finding.severity == "error" for finding in findings)
        else "CLEAN"
    )
    return AnnotationLeakageReport(
        status=status,
        group_policy=group_policy,
        checked_records=len(records),
        findings=tuple(findings),
        unknown_identity_annotation_ids=unknown_identity,
        dataset_origin_conflicts=dataset_origin_conflicts,
        split_assignment=split_assignment,
        unassigned_annotation_ids=unassigned,
        split_ready=split_ready,
    )


__all__ = [
    "ANNOTATION_GROUP_POLICIES",
    "LEAKAGE_CLAIM_BOUNDARY",
    "AnnotationLeakageReport",
    "LeakageError",
    "LeakageFinding",
    "detect_annotation_leakage",
]
