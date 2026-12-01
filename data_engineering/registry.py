"""Acquisition-readiness registry loader and validation.

The registry records what is locally present, what was verified from an
authoritative source, and what the user must do manually. It never downloads
data, accepts licences, submits access requests or asserts research results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional

DEFAULT_REGISTRY_PATH = Path(__file__).with_name("dataset_registry.json")

FINAL_STATUSES = frozenset(
    {
        "IMPLEMENTED AND TESTED",
        "IMPLEMENTED BUT NOT TESTED",
        "PARTIALLY IMPLEMENTED",
        "BLOCKED",
        "NOT IMPLEMENTED",
    }
)

_REQUIRED_ENTRY_FIELDS = (
    "id",
    "display_name",
    "adapter",
    "modality",
    "official_sources",
    "licence",
    "access",
    "local_availability",
    "required_metadata",
    "recommended_group_policy",
    "split_roles",
    "research_use",
    "status",
    "blocking_reason",
)


class RegistryError(ValueError):
    """Raised when the acquisition registry is invalid or cannot be read."""


def load_registry(path: Optional[Path] = None) -> dict[str, Any]:
    """Read and validate the acquisition-readiness registry."""

    registry_path = Path(path).expanduser() if path is not None else DEFAULT_REGISTRY_PATH
    if not registry_path.is_file():
        raise FileNotFoundError(f"Dataset registry not found: {registry_path}")
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegistryError(f"{registry_path}: invalid JSON: {exc.msg}") from exc

    if not isinstance(registry, dict):
        raise RegistryError("Registry root must be a JSON object")
    declared = registry.get("status_vocabulary")
    if declared != sorted(FINAL_STATUSES) and set(declared or ()) != FINAL_STATUSES:
        raise RegistryError("Registry status_vocabulary must list the five allowed final statuses")
    datasets = registry.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise RegistryError("Registry must contain a non-empty datasets list")

    seen: set[str] = set()
    for index, entry in enumerate(datasets, start=1):
        if not isinstance(entry, Mapping):
            raise RegistryError(f"Dataset entry {index} must be an object")
        missing = [field for field in _REQUIRED_ENTRY_FIELDS if field not in entry]
        if missing:
            raise RegistryError(f"Dataset entry {index} is missing fields: {missing}")
        dataset_id = str(entry["id"])
        if not dataset_id or dataset_id in seen:
            raise RegistryError(f"Duplicate or empty dataset id at entry {index}: {dataset_id!r}")
        seen.add(dataset_id)
        if entry["status"] not in FINAL_STATUSES:
            raise RegistryError(
                f"Dataset {dataset_id}: status {entry['status']!r} is not an allowed final status"
            )
        for section in ("licence", "access", "local_availability", "research_use"):
            if not isinstance(entry[section], Mapping):
                raise RegistryError(f"Dataset {dataset_id}: {section} must be an object")
        if not isinstance(entry["official_sources"], list):
            raise RegistryError(f"Dataset {dataset_id}: official_sources must be a list")
        if not isinstance(entry["required_metadata"], list):
            raise RegistryError(f"Dataset {dataset_id}: required_metadata must be a list")
        if not isinstance(entry["split_roles"], list):
            raise RegistryError(f"Dataset {dataset_id}: split_roles must be a list")
        if not isinstance(entry["modality"], list):
            raise RegistryError(f"Dataset {dataset_id}: modality must be a list")
        if entry["status"] == "BLOCKED" and not entry["blocking_reason"]:
            raise RegistryError(f"Dataset {dataset_id}: BLOCKED entries need a blocking_reason")

    registry["registry_path"] = str(registry_path.resolve())
    return registry


def get_entry(registry: Mapping[str, Any], dataset_id: str) -> dict[str, Any]:
    """Return one registry entry by stable id."""

    for entry in registry.get("datasets", []):
        if str(entry.get("id")) == dataset_id:
            return dict(entry)
    raise KeyError(f"Unknown registry dataset id: {dataset_id}")


def list_entry_summaries(registry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return a compact, non-sensitive registry summary."""

    return [
        {
            "id": entry.get("id"),
            "display_name": entry.get("display_name"),
            "modality": list(entry.get("modality", [])),
            "status": entry.get("status"),
            "local_availability": entry.get("local_availability", {}).get("status"),
            "licence_status": entry.get("licence", {}).get("status"),
            "access_status": entry.get("access", {}).get("status"),
            "research_use_allowed": bool(entry.get("research_use", {}).get("allowed")),
            "blocking_reason": entry.get("blocking_reason"),
        }
        for entry in registry.get("datasets", [])
    ]


def _tokens(value: str) -> set[str]:
    normalized = value.lower().replace("_", "-").replace("/", "-").replace(" ", "-")
    normalized = "".join(char if char.isalnum() or char == "-" else "" for char in normalized)
    return {part for part in normalized.split("-") if part}


def find_entry_for_source(registry: Mapping[str, Any], dataset_source: Any) -> Optional[dict[str, Any]]:
    """Match a manifest dataset_source to a registry entry without guessing.

    Matching is based on explicit tokens in the source string and registry
    identifiers/adapter names. No match means the source must be reviewed.
    """

    if not isinstance(dataset_source, str) or not dataset_source.strip():
        return None
    source_tokens = _tokens(dataset_source)
    source_lower = dataset_source.lower()
    best: Optional[tuple[int, dict[str, Any]]] = None
    for entry in registry.get("datasets", []):
        alias_tokens = _tokens(f"{entry.get('id','')} {entry.get('display_name','')} {entry.get('adapter','')}")
        score = len(source_tokens & alias_tokens)
        if "swecha" in source_lower and "swecha" in entry.get("id", "").lower():
            score += 5
        if "synthetic" in source_lower and "synthetic" in entry.get("id", "").lower():
            score += 5
        if score and (best is None or score > best[0]):
            best = (score, dict(entry))
    return best[1] if best else None


def registry_blockers(entry: Mapping[str, Any]) -> list[str]:
    """Return exact reasons why a registry entry is not acquisition-ready."""

    blockers: list[str] = []
    status = str(entry.get("status", ""))
    if status == "BLOCKED":
        blockers.append(str(entry.get("blocking_reason") or "registry status is BLOCKED"))
    if entry.get("local_availability", {}).get("status") != "PRESENT":
        blockers.append("no verified local copy is registered")
    licence_status = str(entry.get("licence", {}).get("status", ""))
    if licence_status in {"UNVERIFIED", ""}:
        blockers.append("licence/terms are UNVERIFIED")
    if entry.get("licence", {}).get("accepted") is True:
        blockers.append("registry records a licence acceptance that this workflow cannot perform")
    if not entry.get("research_use", {}).get("allowed"):
        blockers.append(
            str(entry.get("research_use", {}).get("reason") or "research use is not allowed")
        )
    return blockers


__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "FINAL_STATUSES",
    "RegistryError",
    "find_entry_for_source",
    "get_entry",
    "list_entry_summaries",
    "load_registry",
    "registry_blockers",
]
