"""Command-line tooling for dataset engineering through Phase 3G.4.

Run with::

    python -m data_engineering.cli <command> --help

No command downloads data, trains a model or changes checkpoints.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from .adapters import get_adapter, list_adapters
from .adapters.faceforensics import (
    DATASET_SOURCE,
    MEDIA_SUBDIRS,
    load_authorization_evidence,
)
from .adapters.dfdc_preview import (
    DATASET_SOURCE as DFDC_DATASET_SOURCE,
    load_authorization_evidence as load_dfdc_authorization_evidence,
)
from .adapters.forgerynet import (
    DATASET_ID as FORGERYNET_DATASET_ID,
    DATASET_SOURCE as FORGERYNET_DATASET_SOURCE,
    STATE_GOVERNANCE_BLOCKED as FORGERYNET_STATE_GOVERNANCE_BLOCKED,
    STATE_RESEARCH_ELIGIBLE as FORGERYNET_STATE_RESEARCH_ELIGIBLE,
    load_authorization_evidence as load_forgerynet_authorization_evidence,
)
from .audit import audit_manifest, write_json_report, write_markdown_report
from .annotation_governance import (
    assess_annotation_bundle,
    load_annotation_bundle,
)
from .temporal_annotations import (
    load_annotation_document,
    summarize_annotation_quality,
    validate_annotation_document,
)
from .temporal_leakage import detect_annotation_leakage
from core.evaluation import (
    ResearchClaimEvidence,
    assess_research_claim,
    binary_classification_metrics,
    calibration_summary,
    fit_temperature,
    temperature_scale,
)
from core.reproducibility import (
    audit_checkpoint,
    assess_release_readiness,
    current_release_readiness,
    inspect_audit_chain,
    validate_provenance_payload,
)
from .dfdc_preview_onboarding import (
    build_experiment_readiness as build_dfdc_experiment_readiness,
    build_onboarding_audit as build_dfdc_onboarding_audit,
    discover_dataset as discover_dfdc_preview_dataset,
)
from .faceforensics_onboarding import (
    build_onboarding_audit,
    check_split_leakage,
    discover_dataset,
)
from .forgerynet_onboarding import (
    build_experiment_readiness as build_forgerynet_experiment_readiness,
    build_inventory as build_forgerynet_inventory_report,
    build_onboarding_audit as build_forgerynet_onboarding_audit,
    discover_dataset as discover_forgerynet_dataset,
)
from .governance import validate_governance
from .manifest import (
    ManifestValidationError,
    read_manifest,
    resolve_file_path,
    validate_records,
    write_manifest,
)
from .protocols import SCENARIO_SPECS, ProtocolError, prepare_split_scenario
from .readiness import training_readiness_report
from .registry import (
    RegistryError,
    get_entry,
    list_entry_summaries,
    load_registry,
    registry_blockers,
)
from .research_report import build_research_readiness_report
from .splitting import (
    GROUP_POLICIES,
    SPLIT_NAMES,
    SplitError,
    split_manifest,
    write_split_manifest,
)
from .swecha import SwechaPolicyError, build_telugu_evaluation_protocol
from .video_frames import (
    FrameExtractionConfig,
    FrameExtractionError,
    extract_frames,
)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _read_valid_manifest(path: Path) -> list[dict[str, Any]]:
    return validate_records(read_manifest(Path(path).expanduser()))


def _assert_files_exist(records: list[dict[str, Any]], base_dir: Optional[Path]) -> None:
    missing = [
        str(record["sample_id"])
        for record in records
        if not resolve_file_path(record, base_dir).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Manifest references {len(missing)} missing files: {missing[:10]}"
        )


def _add_manifest_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", required=True, help="Path to a versioned JSONL manifest")
    parser.add_argument(
        "--base-dir",
        default=None,
        help="Directory that relative file_path values resolve against (default: manifest dir)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate", help="Strictly validate a manifest")
    _add_manifest_args(validate_parser)
    validate_parser.add_argument(
        "--check-files", action="store_true", help="Also require referenced files to exist"
    )

    audit_parser = subparsers.add_parser("audit", help="Generate dataset quality reports")
    _add_manifest_args(audit_parser)
    audit_parser.add_argument("--json-report", default=None)
    audit_parser.add_argument("--markdown-report", default=None)
    audit_parser.add_argument("--force", action="store_true", help="Replace existing report files")

    split_parser = subparsers.add_parser("split", help="Create reproducible group-aware splits")
    _add_manifest_args(split_parser)
    split_parser.add_argument("--output-dir", required=True)
    split_parser.add_argument("--ratios", nargs=3, type=float, metavar=("TRAIN", "VAL", "TEST"), default=(0.7, 0.15, 0.15))
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument(
        "--group-policy", choices=GROUP_POLICIES, default="identity"
    )
    split_parser.add_argument(
        "--allow-unknown-groups",
        action="store_true",
        help="Explicitly accept sample-level splitting when group metadata is absent",
    )
    split_parser.add_argument("--force", action="store_true", help="Replace existing split files")

    adapters_parser = subparsers.add_parser("adapters", help="List adapter availability")
    adapters_parser.add_argument("--name", default=None, help="Show one adapter contract/status")

    discover_parser = subparsers.add_parser(
        "discover", help="Run a local adapter and write a candidate manifest"
    )
    discover_parser.add_argument("--adapter", default="generic_local_folder")
    discover_parser.add_argument("--root", required=True, help="Local dataset root")
    discover_parser.add_argument("--dataset-source", default="LOCAL_UNSPECIFIED")
    discover_parser.add_argument("--modality", default="image")
    discover_parser.add_argument("--annotation-path", default=None)
    discover_parser.add_argument("--output-manifest", required=True)
    discover_parser.add_argument("--force", action="store_true")

    telugu_parser = subparsers.add_parser(
        "telugu-eval", help="Build the separate Telugu evaluation protocol"
    )
    _add_manifest_args(telugu_parser)
    telugu_parser.add_argument("--split-dir", default=None, help="Optional generated split directory")
    telugu_parser.add_argument("--output", required=True)
    telugu_parser.add_argument("--force", action="store_true")

    registry_parser = subparsers.add_parser(
        "registry", help="Show acquisition-readiness registry entries"
    )
    registry_parser.add_argument("--dataset", default=None, help="Show one dataset entry")
    registry_parser.add_argument("--registry-path", default=None)

    governance_parser = subparsers.add_parser(
        "governance", help="Validate provenance, licence, consent and research eligibility"
    )
    _add_manifest_args(governance_parser)
    governance_parser.add_argument("--json-report", default=None)
    governance_parser.add_argument("--registry-path", default=None)
    governance_parser.add_argument("--force", action="store_true")

    protocol_parser = subparsers.add_parser(
        "protocol", help="Prepare a research split or integrity protocol"
    )
    _add_manifest_args(protocol_parser)
    protocol_parser.add_argument("--scenario", required=True, choices=sorted(SCENARIO_SPECS))
    protocol_parser.add_argument("--output", required=True)
    protocol_parser.add_argument("--seed", type=int, default=42)
    protocol_parser.add_argument("--force", action="store_true")

    research_parser = subparsers.add_parser(
        "research-report", help="Build the consolidated Phase 2 readiness report"
    )
    _add_manifest_args(research_parser)
    research_parser.add_argument("--output", required=True)
    research_parser.add_argument(
        "--scenario", action="append", choices=sorted(SCENARIO_SPECS), default=None
    )
    research_parser.add_argument("--seed", type=int, default=42)
    research_parser.add_argument("--registry-path", default=None)
    research_parser.add_argument("--force", action="store_true")

    readiness_parser = subparsers.add_parser(
        "training-readiness", help="Report training/evaluation interface readiness"
    )
    readiness_parser.add_argument("--manifest", default=None)
    readiness_parser.add_argument("--base-dir", default=None)
    readiness_parser.add_argument("--output", default=None)
    readiness_parser.add_argument("--force", action="store_true")

    ff_discover = subparsers.add_parser(
        "ff-discover", help="Discover and map an authorized local FaceForensics++ copy"
    )
    ff_discover.add_argument("--root", default=None, help="Local dataset root (or set the env var)")
    ff_discover.add_argument("--annotation-path", required=True)
    ff_discover.add_argument("--authorization-path", default=None)
    ff_discover.add_argument("--dataset-version", default=None)
    ff_discover.add_argument("--media-subdir", choices=MEDIA_SUBDIRS, default="videos")
    ff_discover.add_argument("--modality", choices=("video", "image"), default=None)
    ff_discover.add_argument("--output-dir", required=True)
    ff_discover.add_argument("--force", action="store_true")

    ff_audit = subparsers.add_parser(
        "ff-audit", help="Audit FaceForensics++ inventory, governance and training readiness"
    )
    _add_manifest_args(ff_audit)
    ff_audit.add_argument("--root", default=None)
    ff_audit.add_argument("--authorization-path", default=None)
    ff_audit.add_argument("--output-dir", required=True)
    ff_audit.add_argument("--force", action="store_true")

    ff_frames = subparsers.add_parser(
        "ff-frames", help="Extract bounded, deterministic frames with provenance"
    )
    _add_manifest_args(ff_frames)
    ff_frames.add_argument("--output-dir", required=True)
    ff_frames.add_argument("--max-frames", type=int, default=8)
    ff_frames.add_argument("--start-fraction", type=float, default=0.0)
    ff_frames.add_argument("--end-fraction", type=float, default=1.0)
    ff_frames.add_argument("--image-format", choices=("png", "jpg"), default="png")
    ff_frames.add_argument("--version", default="faceforensics_frame_v1")
    ff_frames.add_argument("--force", action="store_true")

    ff_split = subparsers.add_parser(
        "ff-split", help="Create a leakage-checked group-disjoint research split"
    )
    _add_manifest_args(ff_split)
    ff_split.add_argument("--output-dir", required=True)
    ff_split.add_argument(
        "--ratios", nargs=3, type=float, metavar=("TRAIN", "VAL", "TEST"), default=(0.7, 0.15, 0.15)
    )
    ff_split.add_argument("--seed", type=int, default=42)
    ff_split.add_argument(
        "--group-policy",
        choices=("source_video", "identity", "split_group"),
        default="source_video",
    )
    ff_split.add_argument("--force", action="store_true")

    dfdc_discover = subparsers.add_parser(
        "dfdc-discover", help="Discover and map a local DFDC Preview copy"
    )
    dfdc_discover.add_argument("--root", default=None, help="Local dataset root (or set the env var)")
    dfdc_discover.add_argument("--annotation-path", required=True)
    dfdc_discover.add_argument("--authorization-path", default=None)
    dfdc_discover.add_argument("--dataset-version", default=None)
    dfdc_discover.add_argument("--dataset-source", default=DFDC_DATASET_SOURCE)
    dfdc_discover.add_argument("--output-dir", required=True)
    dfdc_discover.add_argument("--force", action="store_true")

    dfdc_audit = subparsers.add_parser(
        "dfdc-audit", help="Audit DFDC Preview inventory, governance and training readiness"
    )
    _add_manifest_args(dfdc_audit)
    dfdc_audit.add_argument("--root", default=None)
    dfdc_audit.add_argument("--authorization-path", default=None)
    dfdc_audit.add_argument("--output-dir", required=True)
    dfdc_audit.add_argument("--force", action="store_true")

    dfdc_frames = subparsers.add_parser(
        "dfdc-frames", help="Extract bounded, deterministic DFDC Preview frames"
    )
    _add_manifest_args(dfdc_frames)
    dfdc_frames.add_argument("--output-dir", required=True)
    dfdc_frames.add_argument("--max-frames", type=int, default=8)
    dfdc_frames.add_argument("--start-fraction", type=float, default=0.0)
    dfdc_frames.add_argument("--end-fraction", type=float, default=1.0)
    dfdc_frames.add_argument("--image-format", choices=("png", "jpg"), default="png")
    dfdc_frames.add_argument("--version", default="dfdc_preview_frame_v1")
    dfdc_frames.add_argument("--force", action="store_true")

    dfdc_split = subparsers.add_parser(
        "dfdc-split", help="Create a leakage-checked group-disjoint DFDC Preview split"
    )
    _add_manifest_args(dfdc_split)
    dfdc_split.add_argument("--output-dir", required=True)
    dfdc_split.add_argument(
        "--ratios", nargs=3, type=float, metavar=("TRAIN", "VAL", "TEST"), default=(0.7, 0.15, 0.15)
    )
    dfdc_split.add_argument("--seed", type=int, default=42)
    dfdc_split.add_argument(
        "--group-policy",
        choices=("source_video", "identity", "split_group"),
        default="source_video",
    )
    dfdc_split.add_argument("--force", action="store_true")

    dfdc_readiness = subparsers.add_parser(
        "dfdc-readiness", help="Report dataset and experiment readiness without training"
    )
    _add_manifest_args(dfdc_readiness)
    dfdc_readiness.add_argument("--root", default=None)
    dfdc_readiness.add_argument("--authorization-path", default=None)
    dfdc_readiness.add_argument("--split-dir", default=None)
    dfdc_readiness.add_argument("--split-reference", default=None)
    dfdc_readiness.add_argument("--experiment-config", default=None)
    dfdc_readiness.add_argument("--output", required=True)
    dfdc_readiness.add_argument("--force", action="store_true")

    forgerynet_discover = subparsers.add_parser(
        "forgerynet-discover",
        help="Discover and map an authorized local ForgeryNet copy",
    )
    forgerynet_discover.add_argument("--root", default=None)
    forgerynet_discover.add_argument("--annotation-path", required=True)
    forgerynet_discover.add_argument("--integrity-path", default=None)
    forgerynet_discover.add_argument("--access-evidence-path", default=None)
    forgerynet_discover.add_argument("--authorization-path", default=None)
    forgerynet_discover.add_argument("--dataset-version", default=None)
    forgerynet_discover.add_argument("--dataset-source", default=FORGERYNET_DATASET_SOURCE)
    forgerynet_discover.add_argument("--output-dir", required=True)
    forgerynet_discover.add_argument("--force", action="store_true")

    forgerynet_audit = subparsers.add_parser(
        "forgerynet-audit",
        help="Audit ForgeryNet inventory, governance and training readiness",
    )
    _add_manifest_args(forgerynet_audit)
    forgerynet_audit.add_argument("--root", default=None)
    forgerynet_audit.add_argument("--integrity-path", default=None)
    forgerynet_audit.add_argument("--access-evidence-path", default=None)
    forgerynet_audit.add_argument("--authorization-path", default=None)
    forgerynet_audit.add_argument("--output-dir", required=True)
    forgerynet_audit.add_argument("--force", action="store_true")

    forgerynet_readiness = subparsers.add_parser(
        "forgerynet-readiness",
        help="Report ForgeryNet dataset and experiment readiness without training",
    )
    _add_manifest_args(forgerynet_readiness)
    forgerynet_readiness.add_argument("--root", default=None)
    forgerynet_readiness.add_argument("--integrity-path", default=None)
    forgerynet_readiness.add_argument("--access-evidence-path", default=None)
    forgerynet_readiness.add_argument("--authorization-path", default=None)
    forgerynet_readiness.add_argument("--split-dir", default=None)
    forgerynet_readiness.add_argument("--split-reference", default=None)
    forgerynet_readiness.add_argument("--experiment-config", default=None)
    forgerynet_readiness.add_argument("--output", required=True)
    forgerynet_readiness.add_argument("--force", action="store_true")

    forgerynet_inventory = subparsers.add_parser(
        "forgerynet-inventory",
        help="Report ForgeryNet inventory counts and metadata consistency",
    )
    _add_manifest_args(forgerynet_inventory)
    forgerynet_inventory.add_argument("--root", default=None)
    forgerynet_inventory.add_argument("--integrity-path", default=None)
    forgerynet_inventory.add_argument("--access-evidence-path", default=None)
    forgerynet_inventory.add_argument("--split-dir", default=None)
    forgerynet_inventory.add_argument("--output", required=True)
    forgerynet_inventory.add_argument("--force", action="store_true")

    forgerynet_integrity = subparsers.add_parser(
        "forgerynet-integrity",
        help="Report ForgeryNet hashes, duplicates, missing media and leakage",
    )
    _add_manifest_args(forgerynet_integrity)
    forgerynet_integrity.add_argument("--root", default=None)
    forgerynet_integrity.add_argument("--integrity-path", default=None)
    forgerynet_integrity.add_argument("--access-evidence-path", default=None)
    forgerynet_integrity.add_argument("--split-dir", default=None)
    forgerynet_integrity.add_argument("--output", required=True)
    forgerynet_integrity.add_argument("--force", action="store_true")

    forgerynet_split = subparsers.add_parser(
        "forgerynet-split",
        help=(
            "Create a leakage-checked group-disjoint ForgeryNet split; refuses "
            "without an authorized local copy and owner-recorded authorization"
        ),
    )
    _add_manifest_args(forgerynet_split)
    forgerynet_split.add_argument("--root", default=None)
    forgerynet_split.add_argument("--integrity-path", default=None)
    forgerynet_split.add_argument("--access-evidence-path", default=None)
    forgerynet_split.add_argument("--authorization-path", default=None)
    forgerynet_split.add_argument("--output-dir", required=True)
    forgerynet_split.add_argument(
        "--ratios", nargs=3, type=float, metavar=("TRAIN", "VAL", "TEST"), default=(0.7, 0.15, 0.15)
    )
    forgerynet_split.add_argument("--seed", type=int, default=42)
    forgerynet_split.add_argument(
        "--group-policy",
        choices=("source_video", "identity", "split_group"),
        default="source_video",
    )
    forgerynet_split.add_argument("--force", action="store_true")

    annotation_validate = subparsers.add_parser(
        "annotation-validate",
        help="Validate temporal annotation JSON documents (read-only)",
    )
    annotation_validate.add_argument(
        "--annotations", nargs="+", required=True, metavar="FILE"
    )
    annotation_validate.add_argument("--output", default=None)
    annotation_validate.add_argument("--force", action="store_true")

    annotation_audit = subparsers.add_parser(
        "annotation-audit",
        help="Summarize temporal annotation quality and review state (read-only)",
    )
    annotation_audit.add_argument(
        "--annotations", nargs="+", required=True, metavar="FILE"
    )
    annotation_audit.add_argument("--output", default=None)
    annotation_audit.add_argument("--force", action="store_true")

    annotation_leakage = subparsers.add_parser(
        "annotation-leakage",
        help="Audit annotation group leakage across a declared split (read-only)",
    )
    annotation_leakage.add_argument("--bundle", required=True, metavar="FILE")
    annotation_leakage.add_argument("--output", default=None)
    annotation_leakage.add_argument("--force", action="store_true")

    annotation_readiness = subparsers.add_parser(
        "annotation-readiness",
        help="Evaluate temporal annotation readiness gates A-I (read-only)",
    )
    annotation_readiness.add_argument("--bundle", required=True, metavar="FILE")
    annotation_readiness.add_argument("--output", default=None)
    annotation_readiness.add_argument("--force", action="store_true")

    evaluation_metrics = subparsers.add_parser(
        "evaluation-metrics",
        help="Compute binary classification metrics from a JSON sample file (read-only)",
    )
    evaluation_metrics.add_argument("--samples", required=True, metavar="FILE")
    evaluation_metrics.add_argument("--threshold", type=float, default=0.5)
    evaluation_metrics.add_argument("--output", default=None)
    evaluation_metrics.add_argument("--force", action="store_true")

    evaluation_calibration = subparsers.add_parser(
        "evaluation-calibration",
        help="Fit temperature scaling on an approved calibration/validation split (read-only)",
    )
    evaluation_calibration.add_argument("--samples", required=True, metavar="FILE")
    evaluation_calibration.add_argument("--split-role", required=True)
    evaluation_calibration.add_argument("--checkpoint-sha256", required=True)
    evaluation_calibration.add_argument("--model-id", required=True)
    evaluation_calibration.add_argument("--output", default=None)
    evaluation_calibration.add_argument("--force", action="store_true")

    evaluation_readiness = subparsers.add_parser(
        "evaluation-readiness",
        help="Assess the research-claim readiness gate from JSON evidence (read-only)",
    )
    evaluation_readiness.add_argument("--evidence", required=True, metavar="FILE")
    evaluation_readiness.add_argument("--output", default=None)
    evaluation_readiness.add_argument("--force", action="store_true")

    provenance_validate = subparsers.add_parser(
        "provenance-validate",
        help="Validate an experiment provenance manifest (read-only)",
    )
    provenance_validate.add_argument("--manifest", required=True, metavar="FILE")
    provenance_validate.add_argument("--output", default=None)
    provenance_validate.add_argument("--force", action="store_true")

    checkpoint_audit = subparsers.add_parser(
        "checkpoint-audit",
        help="Hash and audit one checkpoint without deserializing it (read-only)",
    )
    checkpoint_audit.add_argument("--checkpoint", required=True, metavar="FILE")
    checkpoint_audit.add_argument("--base-dir", default=None)
    checkpoint_audit.add_argument("--protected-sha256", default=None)
    checkpoint_audit.add_argument("--output", default=None)
    checkpoint_audit.add_argument("--force", action="store_true")

    audit_chain_verify = subparsers.add_parser(
        "audit-chain-verify",
        help="Verify a Phase 3L audit hash chain (read-only)",
    )
    audit_chain_verify.add_argument("--chain", required=True, metavar="FILE")
    audit_chain_verify.add_argument("--trusted-root", default=None)
    audit_chain_verify.add_argument("--output", default=None)
    audit_chain_verify.add_argument("--force", action="store_true")

    release_readiness = subparsers.add_parser(
        "research-release-readiness",
        help="Report software/research/production release readiness (read-only)",
    )
    release_readiness.add_argument("--evidence", default=None, metavar="FILE")
    release_readiness.add_argument("--output", default=None)
    release_readiness.add_argument("--force", action="store_true")

    return parser


def _cmd_validate(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    if args.check_files:
        _assert_files_exist(records, base_dir)
    _print_json(
        {
            "status": "valid",
            "manifest": str(manifest_path.resolve()),
            "records": len(records),
            "files_checked": bool(args.check_files),
        }
    )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    raw_records = read_manifest(manifest_path)
    report = audit_manifest(raw_records, base_dir=base_dir, check_files=True)
    if args.json_report:
        path = write_json_report(report, Path(args.json_report), overwrite=args.force)
        report["json_report"] = str(path.resolve())
    if args.markdown_report:
        path = write_markdown_report(
            report, Path(args.markdown_report), overwrite=args.force
        )
        report["markdown_report"] = str(path.resolve())
    _print_json(report)
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    _assert_files_exist(records, base_dir)
    plan = split_manifest(
        records,
        ratios=tuple(args.ratios),
        seed=args.seed,
        group_policy=args.group_policy,
        allow_unknown_groups=args.allow_unknown_groups,
    )
    paths = write_split_manifest(plan, Path(args.output_dir), overwrite=args.force)
    _print_json(
        {
            "status": "completed",
            "outputs": {name: str(path.resolve()) for name, path in paths.items()},
            "report": plan.report,
        }
    )
    return 0


def _cmd_adapters(args: argparse.Namespace) -> int:
    if args.name:
        adapter = get_adapter(args.name)
        result = adapter.discover(None) if adapter.availability != "AVAILABLE" else None
        payload = {
            "name": adapter.name,
            "modalities": list(adapter.modalities),
            "availability": adapter.availability,
            "status": result.to_dict() if result else "available_for_local_discovery",
        }
        if hasattr(adapter, "spec"):
            payload["expected_layout"] = adapter.spec.expected_layout
            payload["access_notes"] = adapter.spec.access_notes
            payload["required_metadata"] = list(adapter.spec.required_metadata)
        _print_json(payload)
        return 0
    _print_json({"adapters": list_adapters()})
    return 0


def _cmd_discover(args: argparse.Namespace) -> int:
    adapter = get_adapter(args.adapter)
    result = adapter.discover(
        Path(args.root).expanduser(),
        dataset_source=args.dataset_source,
        modality=args.modality,
        annotation_path=(
            Path(args.annotation_path).expanduser() if args.annotation_path else None
        ),
    )
    payload = result.to_dict()
    if result.records:
        output = write_manifest(
            result.records, Path(args.output_manifest), overwrite=args.force
        )
        payload["manifest"] = str(output.resolve())
    _print_json(payload)
    return 0 if result.status == "COMPLETED" else 2


def _cmd_telugu_eval(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    _assert_files_exist(records, base_dir)

    split_plan = None
    if args.split_dir:
        split_dir = Path(args.split_dir).expanduser()
        split_plan = {
            name: _read_valid_manifest(split_dir / f"{name}_manifest.jsonl")
            for name in SPLIT_NAMES
            if (split_dir / f"{name}_manifest.jsonl").is_file()
        }
        if not split_plan:
            raise FileNotFoundError(f"No split manifests found in {split_dir}")

    protocol = build_telugu_evaluation_protocol(records, split_plan=split_plan)
    output = Path(args.output).expanduser()
    if output.exists() and not args.force:
        raise FileExistsError(f"Protocol already exists: {output}. Use --force to replace it.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(protocol, indent=2, sort_keys=True), encoding="utf-8")
    protocol["output"] = str(output.resolve())
    _print_json(protocol)
    return 0 if protocol["status"] == "COMPLETED" else 2


def _write_new_json(payload: Mapping[str, Any], path: Path, force: bool) -> Path:
    output = Path(path).expanduser()
    return write_json_report(payload, output, overwrite=force)


def _cmd_registry(args: argparse.Namespace) -> int:
    registry = load_registry(Path(args.registry_path) if args.registry_path else None)
    if args.dataset:
        payload = {"entry": get_entry(registry, args.dataset)}
    else:
        payload = {
            "registry_version": registry.get("registry_version"),
            "verification_date": registry.get("verification_date"),
            "policy": registry.get("policy"),
            "entries": list_entry_summaries(registry),
        }
    _print_json(payload)
    return 0


def _cmd_governance(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = read_manifest(manifest_path)
    registry = load_registry(Path(args.registry_path) if args.registry_path else None)
    report = validate_governance(records, base_dir=base_dir, registry=registry)
    if args.json_report:
        path = _write_new_json(report, Path(args.json_report), args.force)
        report["json_report"] = str(path.resolve())
    _print_json(report)
    return 0 if report["research_readiness_status"] != "BLOCKED" else 2


def _cmd_protocol(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    report = prepare_split_scenario(
        records, scenario=args.scenario, seed=args.seed, base_dir=base_dir
    )
    path = _write_new_json(report, Path(args.output), args.force)
    report["output"] = str(path.resolve())
    _print_json(report)
    return 0 if report["status"] == "COMPLETED" else 2


def _cmd_research_report(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    scenarios = args.scenario if args.scenario else None
    report = build_research_readiness_report(
        records,
        base_dir=base_dir,
        scenarios=scenarios,
        seed=args.seed,
        registry_path=Path(args.registry_path) if args.registry_path else None,
    )
    path = _write_new_json(report, Path(args.output), args.force)
    report["output"] = str(path.resolve())
    _print_json(report)
    return 0 if report["status"] != "BLOCKED" else 2


def _cmd_training_readiness(args: argparse.Namespace) -> int:
    records = None
    base_dir = None
    if args.manifest:
        manifest_path = Path(args.manifest).expanduser()
        base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
        records = _read_valid_manifest(manifest_path)
    report = training_readiness_report(records, base_dir=base_dir)
    if args.output:
        path = _write_new_json(report, Path(args.output), args.force)
        report["output"] = str(path.resolve())
    _print_json(report)
    return 0 if not report["blocker_details"] else 2


def _cmd_ff_discover(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser() if args.root else None
    adapter = get_adapter("faceforensics++")
    result = adapter.discover(
        root,
        annotation_path=Path(args.annotation_path).expanduser(),
        authorization_path=(
            Path(args.authorization_path).expanduser() if args.authorization_path else None
        ),
        dataset_version=args.dataset_version,
        dataset_source=DATASET_SOURCE,
        media_subdir=args.media_subdir,
        modality=args.modality,
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_json_report(
        result.to_dict(), output_dir / "ff_discovery.json", overwrite=args.force
    )
    payload = result.to_dict()
    payload["report_path"] = str(report_path.resolve())
    if result.records:
        manifest_path = write_manifest(
            result.records,
            output_dir / "faceforensics_manifest.jsonl",
            overwrite=args.force,
        )
        payload["manifest_path"] = str(manifest_path.resolve())
    _print_json(payload)
    return 0 if result.status == "COMPLETED" else 2


def _cmd_ff_audit(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    discovery = discover_dataset(Path(args.root).expanduser() if args.root else None)
    adapter_result = {
        "details": {
            "authorization_evidence": load_authorization_evidence(
                Path(args.authorization_path).expanduser() if args.authorization_path else None
            )
        }
    }
    audit = build_onboarding_audit(
        records,
        base_dir=base_dir,
        discovery=discovery,
        adapter_result=adapter_result,
        registry=load_registry(),
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_json_report(
        audit, output_dir / "ff_onboarding_audit.json", overwrite=args.force
    )
    audit["report_path"] = str(report_path.resolve())
    _print_json(audit)
    return 0 if audit["research_status"] != "BLOCKED" else 2


def _cmd_ff_frames(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    config = FrameExtractionConfig(
        version=args.version,
        max_frames_per_video=args.max_frames,
        start_fraction=args.start_fraction,
        end_fraction=args.end_fraction,
        image_format=args.image_format,
    )
    result = extract_frames(
        records,
        config=config,
        output_dir=Path(args.output_dir).expanduser(),
        base_dir=base_dir,
        overwrite=args.force,
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_json_report(
        config.to_dict(), output_dir / "frames_config.json", overwrite=args.force
    )
    report_path = write_json_report(
        result.report, output_dir / "frame_report.json", overwrite=args.force
    )
    payload = result.to_dict()
    payload["config_path"] = str(config_path.resolve())
    payload["report_path"] = str(report_path.resolve())
    if result.frames:
        manifest_out = write_manifest(
            result.frames, output_dir / "frame_manifest.jsonl", overwrite=args.force
        )
        payload["manifest_path"] = str(manifest_out.resolve())
    _print_json(payload)
    return 0 if result.status == "COMPLETED" else 2


def _cmd_ff_split(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    _assert_files_exist(records, base_dir)
    plan = split_manifest(
        records,
        ratios=tuple(args.ratios),
        seed=args.seed,
        group_policy=args.group_policy,
        allow_unknown_groups=False,
    )
    output_dir = Path(args.output_dir).expanduser()
    paths = write_split_manifest(plan, output_dir, overwrite=args.force)
    leakage = check_split_leakage(plan.splits, group_policy=args.group_policy)
    leakage_path = write_json_report(
        leakage, output_dir / "ff_split_leakage.json", overwrite=args.force
    )
    payload = {
        "status": "completed" if leakage["status"] == "COMPLETED" else "BLOCKED",
        "outputs": {name: str(path.resolve()) for name, path in paths.items()},
        "leakage_report": str(leakage_path.resolve()),
        "group_policy": args.group_policy,
        "split_report": plan.report,
        "leakage": leakage,
    }
    _print_json(payload)
    return 0 if leakage["status"] == "COMPLETED" else 2


def _cmd_dfdc_discover(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser() if args.root else None
    adapter = get_adapter("dfdc-preview")
    result = adapter.discover(
        root,
        annotation_path=Path(args.annotation_path).expanduser(),
        authorization_path=(
            Path(args.authorization_path).expanduser() if args.authorization_path else None
        ),
        dataset_version=args.dataset_version,
        dataset_source=args.dataset_source,
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_json_report(
        result.to_dict(), output_dir / "dfdc_discovery.json", overwrite=args.force
    )
    payload = result.to_dict()
    payload["report_path"] = str(report_path.resolve())
    if result.records:
        manifest_path = write_manifest(
            result.records,
            output_dir / "dfdc_preview_manifest.jsonl",
            overwrite=args.force,
        )
        payload["manifest_path"] = str(manifest_path.resolve())
    _print_json(payload)
    return 0 if result.status == "COMPLETED" else 2


def _dfdc_authorization_result(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "details": {
            "authorization_evidence": load_dfdc_authorization_evidence(
                Path(args.authorization_path).expanduser() if args.authorization_path else None
            )
        }
    }


def _cmd_dfdc_audit(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    discovery = discover_dfdc_preview_dataset(
        Path(args.root).expanduser() if args.root else None
    )
    audit = build_dfdc_onboarding_audit(
        records,
        base_dir=base_dir,
        discovery=discovery,
        adapter_result=_dfdc_authorization_result(args),
        registry=load_registry(),
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_json_report(
        audit, output_dir / "dfdc_onboarding_audit.json", overwrite=args.force
    )
    audit["report_path"] = str(report_path.resolve())
    _print_json(audit)
    return 0 if audit["research_status"] != "BLOCKED" else 2


def _cmd_dfdc_frames(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    config = FrameExtractionConfig(
        version=args.version,
        max_frames_per_video=args.max_frames,
        start_fraction=args.start_fraction,
        end_fraction=args.end_fraction,
        image_format=args.image_format,
    )
    result = extract_frames(
        records,
        config=config,
        output_dir=Path(args.output_dir).expanduser(),
        base_dir=base_dir,
        overwrite=args.force,
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = write_json_report(
        config.to_dict(), output_dir / "frames_config.json", overwrite=args.force
    )
    report_path = write_json_report(
        result.report, output_dir / "frame_report.json", overwrite=args.force
    )
    payload = result.to_dict()
    payload["config_path"] = str(config_path.resolve())
    payload["report_path"] = str(report_path.resolve())
    if result.frames:
        manifest_out = write_manifest(
            result.frames, output_dir / "frame_manifest.jsonl", overwrite=args.force
        )
        payload["manifest_path"] = str(manifest_out.resolve())
    _print_json(payload)
    return 0 if result.status == "COMPLETED" else 2


def _cmd_dfdc_split(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    _assert_files_exist(records, base_dir)
    plan = split_manifest(
        records,
        ratios=tuple(args.ratios),
        seed=args.seed,
        group_policy=args.group_policy,
        allow_unknown_groups=False,
    )
    output_dir = Path(args.output_dir).expanduser()
    paths = write_split_manifest(plan, output_dir, overwrite=args.force)
    leakage = check_split_leakage(plan.splits, group_policy=args.group_policy)
    leakage_path = write_json_report(
        leakage, output_dir / "dfdc_split_leakage.json", overwrite=args.force
    )
    payload = {
        "status": "completed" if leakage["status"] == "COMPLETED" else "BLOCKED",
        "outputs": {name: str(path.resolve()) for name, path in paths.items()},
        "leakage_report": str(leakage_path.resolve()),
        "group_policy": args.group_policy,
        "split_report": plan.report,
        "leakage": leakage,
    }
    _print_json(payload)
    return 0 if leakage["status"] == "COMPLETED" else 2


def _cmd_dfdc_readiness(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)

    splits: dict[str, list[dict[str, Any]]] = {}
    if args.split_dir:
        split_dir = Path(args.split_dir).expanduser()
        splits = {
            name: _read_valid_manifest(split_dir / f"{name}_manifest.jsonl")
            for name in SPLIT_NAMES
            if (split_dir / f"{name}_manifest.jsonl").is_file()
        }
        if not splits:
            raise FileNotFoundError(f"No split manifests found in {split_dir}")

    discovery = discover_dfdc_preview_dataset(
        Path(args.root).expanduser() if args.root else None
    )
    audit = build_dfdc_onboarding_audit(
        records,
        base_dir=base_dir,
        discovery=discovery,
        adapter_result=_dfdc_authorization_result(args),
        splits=splits or None,
        registry=load_registry(),
    )
    config = None
    if args.experiment_config:
        config_path = Path(args.experiment_config).expanduser()
        config = json.loads(config_path.read_text(encoding="utf-8"))
    experiment = build_dfdc_experiment_readiness(
        config,
        governance_report=audit["governance"],
        dataset_gate_evidence=audit["training_readiness"]["dataset_gate_evidence"],
        split_reference_path=(
            Path(args.split_reference).expanduser() if args.split_reference else None
        ),
        registry=load_registry(),
        manifest_records=records,
    )
    payload = {
        "analysis_status": audit["analysis_status"],
        "research_status": audit["research_status"],
        "dataset_gate": audit["training_readiness"]["dataset_gate"],
        "experiment_gate": experiment,
        "blockers": sorted(
            set(list(audit["blockers"]) + list(experiment.get("blockers", [])))
        ),
        "required_user_inputs": audit["required_user_inputs"],
        "claim_boundary": (
            "Readiness output only. No TrainingAuthorization was created and no "
            "training or held-out evaluation was run."
        ),
    }
    output = _write_new_json(payload, Path(args.output), args.force)
    payload["output"] = str(output.resolve())
    _print_json(payload)
    return 0 if payload["research_status"] != "BLOCKED" and experiment["status"] != "BLOCKED" else 2


def _cmd_forgerynet_discover(args: argparse.Namespace) -> int:
    root = Path(args.root).expanduser() if args.root else None
    adapter = get_adapter("forgerynet")
    result = adapter.discover(
        root,
        annotation_path=Path(args.annotation_path).expanduser(),
        integrity_path=(
            Path(args.integrity_path).expanduser() if args.integrity_path else None
        ),
        access_evidence_path=(
            Path(args.access_evidence_path).expanduser()
            if args.access_evidence_path
            else None
        ),
        authorization_path=(
            Path(args.authorization_path).expanduser() if args.authorization_path else None
        ),
        dataset_version=args.dataset_version,
        dataset_source=args.dataset_source,
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_json_report(
        result.to_dict(), output_dir / "forgerynet_discovery.json", overwrite=args.force
    )
    payload = result.to_dict()
    payload["report_path"] = str(report_path.resolve())
    if result.records:
        manifest_path = write_manifest(
            result.records,
            output_dir / "forgerynet_manifest.jsonl",
            overwrite=args.force,
        )
        payload["manifest_path"] = str(manifest_path.resolve())
    _print_json(payload)
    return 0 if result.status == "COMPLETED" else 2


def _forgerynet_authorization_result(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "details": {
            "authorization_evidence": load_forgerynet_authorization_evidence(
                Path(args.authorization_path).expanduser() if args.authorization_path else None
            )
        }
    }


def _cmd_forgerynet_audit(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    discovery = discover_forgerynet_dataset(
        Path(args.root).expanduser() if args.root else None,
        integrity_path=(
            Path(args.integrity_path).expanduser() if args.integrity_path else None
        ),
        access_evidence_path=(
            Path(args.access_evidence_path).expanduser()
            if args.access_evidence_path
            else None
        ),
    )
    audit = build_forgerynet_onboarding_audit(
        records,
        base_dir=base_dir,
        discovery=discovery,
        adapter_result=_forgerynet_authorization_result(args),
        registry=load_registry(),
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = write_json_report(
        audit, output_dir / "forgerynet_onboarding_audit.json", overwrite=args.force
    )
    audit["report_path"] = str(report_path.resolve())
    _print_json(audit)
    return 0 if audit["research_status"] != "BLOCKED" else 2


def _cmd_forgerynet_readiness(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)

    splits: dict[str, list[dict[str, Any]]] = {}
    if args.split_dir:
        split_dir = Path(args.split_dir).expanduser()
        splits = {
            name: _read_valid_manifest(split_dir / f"{name}_manifest.jsonl")
            for name in SPLIT_NAMES
            if (split_dir / f"{name}_manifest.jsonl").is_file()
        }
        if not splits:
            raise FileNotFoundError(f"No split manifests found in {split_dir}")

    discovery = discover_forgerynet_dataset(
        Path(args.root).expanduser() if args.root else None,
        integrity_path=(
            Path(args.integrity_path).expanduser() if args.integrity_path else None
        ),
        access_evidence_path=(
            Path(args.access_evidence_path).expanduser()
            if args.access_evidence_path
            else None
        ),
    )
    audit = build_forgerynet_onboarding_audit(
        records,
        base_dir=base_dir,
        discovery=discovery,
        adapter_result=_forgerynet_authorization_result(args),
        splits=splits or None,
        registry=load_registry(),
    )
    config = None
    if args.experiment_config:
        config_path = Path(args.experiment_config).expanduser()
        config = json.loads(config_path.read_text(encoding="utf-8"))
    experiment = build_forgerynet_experiment_readiness(
        config,
        governance_report=audit["governance"],
        dataset_gate_evidence=audit["training_readiness"]["dataset_gate_evidence"],
        split_reference_path=(
            Path(args.split_reference).expanduser() if args.split_reference else None
        ),
        registry=load_registry(),
        manifest_records=records,
    )
    payload = {
        "analysis_status": audit["analysis_status"],
        "research_status": audit["research_status"],
        "discovery_status": audit["discovery"]["status"],
        "discovery_finding": audit["discovery"].get("finding"),
        "dataset_gate": audit["training_readiness"]["dataset_gate"],
        "governance_evidence_profile": audit["governance_evidence_profile"],
        "localization_readiness": audit["localization_readiness"],
        "experiment_gate": experiment,
        "blockers": sorted(
            set(list(audit["blockers"]) + list(experiment.get("blockers", [])))
        ),
        "required_user_inputs": audit["required_user_inputs"],
        "claim_boundary": (
            "Readiness output only. No TrainingAuthorization was created and no "
            "training or held-out evaluation was run."
        ),
    }
    output = _write_new_json(payload, Path(args.output), args.force)
    payload["output"] = str(output.resolve())
    _print_json(payload)
    return (
        0
        if payload["research_status"] != "BLOCKED" and experiment["status"] != "BLOCKED"
        else 2
    )


def _forgerynet_discovery(args: argparse.Namespace) -> dict[str, Any]:
    return discover_forgerynet_dataset(
        Path(args.root).expanduser() if args.root else None,
        integrity_path=(
            Path(args.integrity_path).expanduser() if args.integrity_path else None
        ),
        access_evidence_path=(
            Path(args.access_evidence_path).expanduser()
            if args.access_evidence_path
            else None
        ),
    )


def _read_split_dir(split_dir: Optional[str]) -> Optional[dict[str, list[dict[str, Any]]]]:
    if not split_dir:
        return None
    directory = Path(split_dir).expanduser()
    splits = {
        name: _read_valid_manifest(directory / f"{name}_manifest.jsonl")
        for name in SPLIT_NAMES
        if (directory / f"{name}_manifest.jsonl").is_file()
    }
    if not splits:
        raise FileNotFoundError(f"No split manifests found in {directory}")
    return splits


def _forgerynet_blockers(
    discovery: Mapping[str, Any],
    inventory: Mapping[str, Any],
    registry: Any,
) -> list[str]:
    """Read-only readiness blockers shared by inventory and integrity reports."""

    entry = get_entry(registry, FORGERYNET_DATASET_ID)
    blockers: list[str] = list(registry_blockers(entry))
    if discovery.get("status") not in {
        FORGERYNET_STATE_GOVERNANCE_BLOCKED,
        FORGERYNET_STATE_RESEARCH_ELIGIBLE,
    }:
        errors = [str(item) for item in discovery.get("errors", [])]
        blockers.extend(errors or [f"discovery status is {discovery.get('status')}"])
    if inventory.get("integrity_status") != "COMPLETED":
        unresolved = sorted(
            name
            for name, value in inventory.get("issues", {}).items()
            if value
        )
        blockers.append(
            "ForgeryNet inventory has unresolved issues: " + ", ".join(unresolved)
        )
    leakage = inventory.get("split_leakage", {})
    if leakage.get("status") == "BLOCKED":
        blockers.append("split leakage check is BLOCKED")
    return sorted(set(blockers))


def _cmd_forgerynet_inventory(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    discovery = _forgerynet_discovery(args)
    splits = _read_split_dir(args.split_dir)
    inventory = build_forgerynet_inventory_report(
        records, base_dir=base_dir, splits=splits
    )
    blockers = _forgerynet_blockers(discovery, inventory, load_registry())
    payload = {
        "analysis_status": "COMPLETED",
        "research_status": "BLOCKED" if blockers else "PENDING_HOLDOUT",
        "discovery_status": discovery.get("status"),
        "discovery_finding": discovery.get("finding"),
        "inventory": inventory,
        "blockers": blockers,
        "claim_boundary": (
            "Inventory counts and metadata-consistency checks only. No research "
            "permission, split approval, TrainingAuthorization or performance "
            "result is implied."
        ),
    }
    output = _write_new_json(payload, Path(args.output), args.force)
    payload["output"] = str(output.resolve())
    _print_json(payload)
    return 0 if payload["research_status"] != "BLOCKED" else 2


def _cmd_forgerynet_integrity(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    discovery = _forgerynet_discovery(args)
    splits = _read_split_dir(args.split_dir)
    inventory = build_forgerynet_inventory_report(
        records, base_dir=base_dir, splits=splits
    )
    blockers = _forgerynet_blockers(discovery, inventory, load_registry())
    payload = {
        "analysis_status": "COMPLETED",
        "research_status": "BLOCKED" if blockers else "PENDING_HOLDOUT",
        "discovery_status": discovery.get("status"),
        "discovery_finding": discovery.get("finding"),
        "integrity": {
            "discovery_integrity": discovery.get("integrity"),
            "file_checks_performed": inventory["file_checks_performed"],
            "integrity_status": inventory["integrity_status"],
            "issues": inventory["issues"],
            "split_leakage": inventory["split_leakage"],
        },
        "blockers": blockers,
        "claim_boundary": (
            "File-hash, duplicate, missing-media and leakage checks over explicit "
            "caller-supplied metadata. No file was modified and no checksum is "
            "asserted from an official source."
        ),
    }
    output = _write_new_json(payload, Path(args.output), args.force)
    payload["output"] = str(output.resolve())
    _print_json(payload)
    return 0 if payload["research_status"] != "BLOCKED" else 2


def _cmd_forgerynet_split(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest).expanduser()
    base_dir = Path(args.base_dir).expanduser() if args.base_dir else manifest_path.parent
    records = _read_valid_manifest(manifest_path)
    _assert_files_exist(records, base_dir)
    discovery = _forgerynet_discovery(args)
    authorization = load_forgerynet_authorization_evidence(
        Path(args.authorization_path).expanduser() if args.authorization_path else None
    )

    refusal_blockers: list[str] = []
    if discovery.get("status") != FORGERYNET_STATE_RESEARCH_ELIGIBLE:
        refusal_blockers.append(
            "discovery status is "
            f"{discovery.get('status')}; a research split requires "
            "PRESENT_RESEARCH_ELIGIBLE"
        )
    if authorization.get("status") != "SUPPLIED_NOT_ACCEPTED_BY_AGENT":
        refusal_blockers.append(
            "authorization evidence status is "
            f"{authorization.get('status')}; owner-recorded authorization is "
            "required before a ForgeryNet research split is created"
        )
    if refusal_blockers:
        payload = {
            "status": "BLOCKED",
            "discovery_status": discovery.get("status"),
            "discovery_finding": discovery.get("finding"),
            "authorization_evidence": authorization,
            "blockers": sorted(set(refusal_blockers)),
            "claim_boundary": (
                "No split file was written. This workflow never approves a "
                "research split, accepts terms or creates a TrainingAuthorization."
            ),
        }
        _print_json(payload)
        return 2

    plan = split_manifest(
        records,
        ratios=tuple(args.ratios),
        seed=args.seed,
        group_policy=args.group_policy,
        allow_unknown_groups=False,
    )
    output_dir = Path(args.output_dir).expanduser()
    paths = write_split_manifest(plan, output_dir, overwrite=args.force)
    leakage = check_split_leakage(plan.splits, group_policy=args.group_policy)
    leakage_path = write_json_report(
        leakage, output_dir / "forgerynet_split_leakage.json", overwrite=args.force
    )
    payload = {
        "status": "completed" if leakage["status"] == "COMPLETED" else "BLOCKED",
        "outputs": {name: str(path.resolve()) for name, path in paths.items()},
        "leakage_report": str(leakage_path.resolve()),
        "group_policy": args.group_policy,
        "split_report": plan.report,
        "leakage": leakage,
        "claim_boundary": (
            "Group-aware candidate split over an authorized local copy. The split "
            "is not an approval; training still requires a scoped written "
            "TrainingAuthorization."
        ),
    }
    _print_json(payload)
    return 0 if leakage["status"] == "COMPLETED" else 2


def _cmd_annotation_validate(args: argparse.Namespace) -> int:
    results = [
        validate_annotation_document(
            load_annotation_document(Path(raw))
        ).to_dict()
        for raw in args.annotations
    ]
    valid = all(item["valid"] for item in results)
    payload = {
        "command": "annotation-validate",
        "status": "VALID" if valid else "INVALID",
        "annotation_count": len(results),
        "results": results,
        "claim_boundary": (
            "Schema validity is a software check, not research authorization."
        ),
    }
    if args.output:
        path = _write_new_json(payload, Path(args.output), args.force)
        payload["output"] = str(path.resolve())
    _print_json(payload)
    return 0 if valid else 1


def _cmd_annotation_audit(args: argparse.Namespace) -> int:
    results = []
    quality = []
    for raw in args.annotations:
        document = load_annotation_document(Path(raw))
        results.append(validate_annotation_document(document).to_dict())
        quality.append(summarize_annotation_quality(document))
    payload = {
        "command": "annotation-audit",
        "status": "COMPLETED",
        "annotation_count": len(results),
        "valid_count": sum(1 for item in results if item["valid"]),
        "results": results,
        "quality": quality,
        "claim_boundary": (
            "Quality summaries describe declared annotations only; they are "
            "not model performance or inter-annotator reliability."
        ),
    }
    if args.output:
        path = _write_new_json(payload, Path(args.output), args.force)
        payload["output"] = str(path.resolve())
    _print_json(payload)
    return 0


def _bundle_leakage(bundle: Mapping[str, Any]):
    annotations = bundle.get("annotations")
    if not isinstance(annotations, list) or not annotations:
        raise ValueError("annotation bundle must supply a non-empty annotations list")
    return detect_annotation_leakage(
        annotations,
        splits=bundle.get("splits"),
        group_policy=str(bundle.get("group_policy", "identity")),
        allow_unknown_groups=bool(bundle.get("allow_unknown_groups", False)),
    )


def _cmd_annotation_leakage(args: argparse.Namespace) -> int:
    bundle = load_annotation_bundle(Path(args.bundle))
    leakage = _bundle_leakage(bundle).to_dict()
    payload = {
        "command": "annotation-leakage",
        "dataset_id": bundle.get("dataset_id"),
        "leakage": leakage,
        "claim_boundary": leakage["claim_boundary"],
    }
    if args.output:
        path = _write_new_json(payload, Path(args.output), args.force)
        payload["output"] = str(path.resolve())
    _print_json(payload)
    return 0 if leakage["status"] == "CLEAN" else 2


def _cmd_annotation_readiness(args: argparse.Namespace) -> int:
    bundle = load_annotation_bundle(Path(args.bundle))
    report = assess_annotation_bundle(bundle)
    if args.output:
        path = _write_new_json(report, Path(args.output), args.force)
        report["output"] = str(path.resolve())
    _print_json(report)
    return 0 if report["readiness"]["overall_status"] == "READY" else 2


def _load_json_object(path: str, name: str) -> dict[str, Any]:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{name} must be a JSON object")
    return payload


def _cmd_evaluation_metrics(args: argparse.Namespace) -> int:
    payload = _load_json_object(args.samples, "samples")
    labels = payload.get("labels")
    scores = payload.get("scores")
    if not isinstance(labels, list) or not isinstance(scores, list):
        raise ValueError("samples must contain 'labels' and 'scores' lists")
    report = binary_classification_metrics(labels, scores, threshold=args.threshold)
    report["command"] = "evaluation-metrics"
    if args.output:
        written = _write_new_json(report, Path(args.output), args.force)
        report["output"] = str(written.resolve())
    _print_json(report)
    return 0


def _cmd_evaluation_calibration(args: argparse.Namespace) -> int:
    payload = _load_json_object(args.samples, "samples")
    logits = payload.get("logits")
    labels = payload.get("labels")
    if not isinstance(logits, list) or not isinstance(labels, list):
        raise ValueError("samples must contain 'logits' and 'labels' lists")
    artifact = fit_temperature(
        logits,
        labels,
        split_role=args.split_role,
        checkpoint_sha256=args.checkpoint_sha256,
        model_id=args.model_id,
    )
    report = {
        "command": "evaluation-calibration",
        "artifact": artifact.to_dict(),
        "calibrated_summary": calibration_summary(
            temperature_scale(logits, artifact.temperature).tolist(), labels
        ),
    }
    if args.output:
        written = _write_new_json(report, Path(args.output), args.force)
        report["output"] = str(written.resolve())
    _print_json(report)
    return 0


def _cmd_evaluation_readiness(args: argparse.Namespace) -> int:
    payload = _load_json_object(args.evidence, "evidence")
    allowed = set(ResearchClaimEvidence.__dataclass_fields__)
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"unknown evidence fields: {', '.join(unknown)}")
    assessment = assess_research_claim(ResearchClaimEvidence(**payload))
    report = {
        "command": "evaluation-readiness",
        "assessment": assessment.to_dict(),
    }
    if args.output:
        written = _write_new_json(report, Path(args.output), args.force)
        report["output"] = str(written.resolve())
    _print_json(report)
    return 0 if assessment.research_ready else 2


def _cmd_provenance_validate(args: argparse.Namespace) -> int:
    payload = _load_json_object(args.manifest, "manifest")
    result = validate_provenance_payload(payload)
    report = {"command": "provenance-validate", **result.to_dict()}
    if args.output:
        written = _write_new_json(report, Path(args.output), args.force)
        report["output"] = str(written.resolve())
    _print_json(report)
    return 0 if result.valid else 2


def _cmd_checkpoint_audit(args: argparse.Namespace) -> int:
    protected = None
    if args.protected_sha256:
        protected = {Path(args.checkpoint).name: args.protected_sha256}
    audit = audit_checkpoint(
        args.checkpoint,
        base_dir=Path(args.base_dir) if args.base_dir else None,
        protected_hashes=protected,
    )
    report = {"command": "checkpoint-audit", "audit": audit.to_dict()}
    if args.output:
        written = _write_new_json(report, Path(args.output), args.force)
        report["output"] = str(written.resolve())
    _print_json(report)
    return 0 if audit.integrity_status != "PROTECTED_HASH_MISMATCH" else 2


def _cmd_audit_chain_verify(args: argparse.Namespace) -> int:
    verification = inspect_audit_chain(
        Path(args.chain), trusted_root=args.trusted_root
    )
    report = {"command": "audit-chain-verify", "verification": verification}
    if args.output:
        written = _write_new_json(report, Path(args.output), args.force)
        report["output"] = str(written.resolve())
    _print_json(report)
    return 0 if verification["valid"] else 2


def _cmd_research_release_readiness(args: argparse.Namespace) -> int:
    if args.evidence:
        values = _load_json_object(args.evidence, "evidence")
        report = assess_release_readiness(
            software=values.get("software", {}),
            research=values.get("research", {}),
            production=values.get("production", {}),
        )
    else:
        report = current_release_readiness()
    payload = {"command": "research-release-readiness", **report.to_dict()}
    if args.output:
        written = _write_new_json(payload, Path(args.output), args.force)
        payload["output"] = str(written.resolve())
    _print_json(payload)
    research = report.level("RESEARCH_ARTIFACT_RELEASE")
    return 0 if research.status == "READY" else 2


_COMMANDS = {
    "validate": _cmd_validate,
    "audit": _cmd_audit,
    "split": _cmd_split,
    "adapters": _cmd_adapters,
    "discover": _cmd_discover,
    "telugu-eval": _cmd_telugu_eval,
    "registry": _cmd_registry,
    "governance": _cmd_governance,
    "protocol": _cmd_protocol,
    "research-report": _cmd_research_report,
    "training-readiness": _cmd_training_readiness,
    "ff-discover": _cmd_ff_discover,
    "ff-audit": _cmd_ff_audit,
    "ff-frames": _cmd_ff_frames,
    "ff-split": _cmd_ff_split,
    "dfdc-discover": _cmd_dfdc_discover,
    "dfdc-audit": _cmd_dfdc_audit,
    "dfdc-frames": _cmd_dfdc_frames,
    "dfdc-split": _cmd_dfdc_split,
    "dfdc-readiness": _cmd_dfdc_readiness,
    "forgerynet-discover": _cmd_forgerynet_discover,
    "forgerynet-audit": _cmd_forgerynet_audit,
    "forgerynet-readiness": _cmd_forgerynet_readiness,
    "forgerynet-inventory": _cmd_forgerynet_inventory,
    "forgerynet-integrity": _cmd_forgerynet_integrity,
    "forgerynet-split": _cmd_forgerynet_split,
    "annotation-validate": _cmd_annotation_validate,
    "annotation-audit": _cmd_annotation_audit,
    "annotation-leakage": _cmd_annotation_leakage,
    "annotation-readiness": _cmd_annotation_readiness,
    "evaluation-metrics": _cmd_evaluation_metrics,
    "evaluation-calibration": _cmd_evaluation_calibration,
    "evaluation-readiness": _cmd_evaluation_readiness,
    "provenance-validate": _cmd_provenance_validate,
    "checkpoint-audit": _cmd_checkpoint_audit,
    "audit-chain-verify": _cmd_audit_chain_verify,
    "research-release-readiness": _cmd_research_release_readiness,
}


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except (
        FileExistsError,
        FileNotFoundError,
        ManifestValidationError,
        RegistryError,
        ProtocolError,
        SwechaPolicyError,
        SplitError,
        KeyError,
        ValueError,
    ) as exc:
        print(f"DATASET TOOLING BLOCKED: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
