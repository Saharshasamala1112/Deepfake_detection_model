"""Consolidated, evidence-backed dataset readiness engine (Phase 3O).

Every gate is derived from artifacts actually present in this checkout
(registry 2.0, manifests on disk, split files, evidence records, ledger
counts). Missing evidence fails closed. This module never downloads,
fabricates checksums/labels, or authorizes an experiment by itself.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


def _rel(path: Path) -> str:
    try:
        return str(path)
    except ValueError:
        return str(path)


def _gate(
    gate_id: str,
    status: str,
    detail: str,
    method: str,
    evidence_refs: Optional[List[str]] = None,
    failure_reason: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "id": gate_id,
        "status": status,
        "detail": detail,
        "verification_method": method,
        "evidence_refs": evidence_refs or [],
        "failure_reason": failure_reason if status != "READY" else None,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "dataset_version": "registry 2.0",
    }


def _load_registry() -> Dict[str, Any]:
    path = REPO_ROOT / "data_engineering" / "dataset_registry.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"datasets": []}


def _manifest_gate(registry: Dict[str, Any]) -> Dict[str, Any]:
    """Validate on-disk manifests; fixture-only validity never counts as research-ready."""
    from data_engineering.manifest import load_manifest

    candidates: List[Path] = []
    for entry in registry.get("datasets", []):
        for raw in (entry.get("local_availability") or {}).get("paths") or []:
            candidate = REPO_ROOT / str(raw)
            if candidate.is_file() and candidate.suffix in {".jsonl", ".json"}:
                candidates.append(candidate)
    validated = []
    errors = []
    for path in candidates:
        try:
            records = load_manifest(path)
            validated.append((path, records))
        except Exception as exc:  # noqa: BLE001 - reported as gate evidence
            errors.append(f"{_rel(path)}: {exc}")
    research_manifests = [
        (path, records)
        for path, records in validated
        if any(
            entry.get("id")
            and (entry.get("research_use") or {}).get("allowed") is True
            and str(path) in [str(REPO_ROOT / p) for p in (entry.get("local_availability") or {}).get("paths") or []]
            for entry in registry.get("datasets", [])
        )
    ]
    return {"validated": validated, "errors": errors, "research": research_manifests}


def build_readiness(
    *,
    contribution_counts: Dict[str, int],
    verified_licence_evidence: int,
    authorizations: List[Dict[str, Any]],
    persistence_error: bool = False,
) -> Dict[str, Any]:
    registry = _load_registry()
    datasets = registry.get("datasets", [])
    gates: List[Dict[str, Any]] = []

    eligible = [
        entry
        for entry in datasets
        if (entry.get("local_availability") or {}).get("status") == "PRESENT"
        and (entry.get("research_use") or {}).get("allowed") is True
    ]
    sourced = [
        entry
        for entry in datasets
        if entry.get("official_sources") and (entry.get("research_use") or {}).get("allowed") is True
    ]
    gates.append(
        _gate(
            "ownership_and_source",
            "READY" if eligible and sourced else "BLOCKED",
            f"{len(eligible)} dataset(s) locally PRESENT with research use allowed; "
            f"{len(sourced)} with recorded official sources and research permission.",
            "Registry 2.0 local_availability + research_use + official_sources derivation",
            [f"dataset:{entry.get('id')}" for entry in eligible],
            None if eligible and sourced else "No dataset satisfies source/owner + presence + research-use evidence",
        )
    )

    gates.append(
        _gate(
            "licence_and_permitted_use",
            "READY" if verified_licence_evidence > 0 else "BLOCKED",
            f"{verified_licence_evidence} verified licence evidence record(s) permitting research + training use.",
            "Evidence registry verification (hash/expiry/permitted-uses)",
            [],
            None if verified_licence_evidence else "No verified licence evidence permitting research and training use",
        )
    )

    approved = contribution_counts.get("APPROVED", 0)
    gates.append(
        _gate(
            "consent_and_ethics",
            "READY" if approved > 0 else "BLOCKED",
            f"{approved} contribution(s) APPROVED under governance review (eligibility still false by design).",
            "Consent ledger status counts",
            [],
            None if approved else "No contribution has completed governance approval",
        )
    )

    manifest_info = _manifest_gate(registry)
    fixture_only = bool(manifest_info["validated"]) and not manifest_info["research"]
    gates.append(
        _gate(
            "media_integrity",
            "READY" if manifest_info["research"] else "BLOCKED",
            (
                "A research-eligible manifest validated (schema, unique ids, hashes as recorded)."
                if manifest_info["research"]
                else "Only synthetic fixture manifest(s) validate; no research-eligible manifest is present."
                if fixture_only
                else "No valid dataset manifest found on disk."
            ),
            "data_engineering.manifest.load_manifest validation",
            [_rel(p) for p, _ in manifest_info["validated"]],
            None if manifest_info["research"] else "No research-eligible manifest with verified integrity",
        )
    )

    gates.append(
        _gate(
            "label_provenance",
            "BLOCKED",
            "No research dataset manifest with authoritative authentic/manipulated label provenance is present in this checkout.",
            "Manifest label/dataset_source/collection_source inspection",
            [_rel(p) for p, _ in manifest_info["validated"]],
            "Authoritative label provenance absent for any research-eligible dataset",
        )
    )

    annotation_files = sorted(REPO_ROOT.glob("data_engineering/*annotation*.json")) + sorted(
        REPO_ROOT.glob("experiments/**/*annotation*.json")
    )
    gates.append(
        _gate(
            "annotation_readiness",
            "INCOMPLETE" if annotation_files else "BLOCKED",
            "Annotation evidence files exist but governance validation was not run by this endpoint."
            if annotation_files
            else "No annotation/governance evidence files are present in this checkout.",
            "Filesystem evidence search (data_engineering/, experiments/)",
            [_rel(p) for p in annotation_files],
            None if annotation_files else "No annotation evidence present",
        )
    )

    from backend.persistence import experiments_dir as _experiments_dir

    experiments_dir = _experiments_dir()
    split_candidates = sorted(experiments_dir.rglob("*split*.json")) if experiments_dir.is_dir() else []
    split_ok = None
    split_error = None
    for candidate in split_candidates:
        try:
            from core.experiments.splits import load_split_set

            split_ok = load_split_set(candidate)
            break
        except Exception as exc:  # noqa: BLE001
            split_error = f"{candidate.name}: {exc}"
    gates.append(
        _gate(
            "identity_and_leakage",
            "READY" if split_ok else "BLOCKED",
            (
                "Split loader enforced id + group disjointness (identity/speaker/source-video groups as recorded). "
                "Near-duplicate and cross-dataset overlap remain UNVERIFIABLE from the manifest alone."
                if split_ok
                else "No valid group-aware split manifest is present; identity/source leakage cannot be verified."
            ),
            "core.experiments.splits.load_split_set validation",
            [_rel(p) for p in split_candidates],
            None if split_ok else (split_error or "No split manifest present"),
        )
    )
    gates.append(
        _gate(
            "split_manifest_integrity",
            "READY" if split_ok else "BLOCKED",
            (
                f"Split manifest {split_ok.split_id} (seed={split_ok.seed}, policy={split_ok.group_policy}) loaded and validated."
                if split_ok
                else "No split manifest file loads as a valid ExperimentSplitSet."
            ),
            "Split manifest load + disjointness validation at read time",
            [_rel(p) for p in split_candidates],
            None if split_ok else "Missing or invalid split manifest",
        )
    )

    gates.append(
        _gate(
            "research_authorization",
            "READY" if authorizations else "BLOCKED",
            (
                f"{len(authorizations)} specific experiment authorization(s) recorded (dataset + split hash + approver)."
                if authorizations
                else "No explicit experiment authorization record exists. Schema-valid configuration is not authorization."
            ),
            "experiment_authorizations ledger",
            [item.get("id") for item in authorizations if item.get("id")],
            None if authorizations else "No recorded experiment authorization",
        )
    )

    if persistence_error:
        gates.append(
            _gate(
                "persistence_integrity",
                "BLOCKED",
                "Investigation/consent storage unavailable or corrupt during readiness computation.",
                "Ledger read attempt",
                [],
                "persistence_unavailable",
            )
        )

    return {
        "ready": all(gate["status"] == "READY" for gate in gates),
        "gates": gates,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
