"""Consolidated Phase 2 research-readiness report."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from .governance import validate_governance
from .protocols import SCENARIO_SPECS, prepare_split_scenario
from .readiness import training_readiness_report
from .registry import list_entry_summaries, load_registry

DEFAULT_SCENARIOS = (
    "in_domain",
    "cross_dataset",
    "cross_manipulation",
    "telugu_holdout",
    "speaker_disjoint_audio",
    "audio_video_pair_integrity",
)


def build_research_readiness_report(
    records: Iterable[Mapping[str, Any]],
    *,
    base_dir: Optional[Path] = None,
    scenarios: Optional[Sequence[str]] = None,
    seed: int = 42,
    registry_path: Optional[Path] = None,
    governance: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Combine registry, governance, protocols and training readiness."""

    active_registry = load_registry(registry_path)
    raw_records = list(records)
    active_governance = governance if governance is not None else validate_governance(
        raw_records, base_dir=base_dir, registry=active_registry
    )
    scenario_names = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    unknown = [name for name in scenario_names if name not in SCENARIO_SPECS]
    if unknown:
        raise ValueError(f"Unknown research scenarios: {unknown}")

    scenario_reports: dict[str, Any] = {}
    for name in scenario_names:
        scenario_reports[name] = prepare_split_scenario(
            raw_records, scenario=name, seed=seed, base_dir=base_dir
        )

    readiness = training_readiness_report(
        raw_records,
        base_dir=base_dir,
        registry_path=registry_path,
    )
    registry_status_counts = dict(
        Counter(str(entry.get("status")) for entry in active_registry.get("datasets", []))
    )
    blockers = list(active_governance.get("blockers", []))
    blockers.extend(readiness.get("blocker_details", []))
    for name, report in scenario_reports.items():
        blockers.extend(f"{name}: {reason}" for reason in report.get("blockers", []))

    eligible_count = active_governance.get("counts", {}).get("research_eligible", 0)
    completed_scenarios = sum(
        1 for report in scenario_reports.values() if report.get("status") == "COMPLETED"
    )
    if eligible_count == 0 or completed_scenarios != len(scenario_names):
        final_status = "BLOCKED"
    elif completed_scenarios == len(scenario_names):
        final_status = "PARTIALLY IMPLEMENTED"

    return {
        "status": final_status,
        "phase": "Phase 2 real dataset acquisition, integration and research governance",
        "research_claims_allowed": False,
        "registry": {
            "registry_version": active_registry.get("registry_version"),
            "status_counts": registry_status_counts,
            "entries": list_entry_summaries(active_registry),
        },
        "governance": active_governance,
        "scenario_reports": scenario_reports,
        "training_readiness": readiness,
        "blockers": sorted(set(blockers)),
        "claim_boundary": [
            "No accuracy, precision, recall, F1, AUC or calibration result is claimed.",
            "No cross-dataset generalization is established.",
            "No Telugu deepfake detection, audio deepfake detection or multimodal detection is claimed.",
            "Synthetic fixtures verify software behavior only.",
        ],
        "phase_3_gate": [
            "Obtain authorised local copies of the selected datasets.",
            "Record accepted terms, licence identifiers and consent scope explicitly.",
            "Populate provenance, identity/speaker/source and manipulation annotations.",
            "Regenerate governance and split protocols; require zero hard leakage overlaps.",
            "Only then may a separately approved training/evaluation run be considered.",
        ],
    }


__all__ = ["DEFAULT_SCENARIOS", "build_research_readiness_report"]
