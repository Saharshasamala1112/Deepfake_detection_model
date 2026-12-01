"""Research split protocols and audio-video pair integrity checks.

These builders prepare and verify protocols; they do not train models, compute
metrics or claim generalization. A protocol is BLOCKED whenever the required
metadata or independent groups are absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .manifest import SENTINELS, is_sentinel, resolve_file_path, validate_records
from .splitting import (
    SplitError,
    class_distribution,
    detect_split_overlaps,
    group_value,
    split_manifest,
)
from .swecha import TELUGU_LANGUAGE, build_telugu_evaluation_protocol

SCENARIO_SPECS: dict[str, dict[str, Any]] = {
    "in_domain": {
        "description": "Group-disjoint train/val/test split within one dataset/source.",
        "policy": "identity",
        "claims": "Supports only in-domain evaluation; no cross-dataset generalization claim.",
    },
    "cross_dataset": {
        "description": "Train/validation on all but one source; untouched source as test.",
        "policy": "split_group",
        "claims": "Supports cross-dataset evaluation only if sources and groups are disjoint.",
    },
    "cross_manipulation": {
        "description": "Hold out one explicit manipulation type and split real/fake groups.",
        "policy": "identity",
        "claims": "Supports manipulation-type holdout only; never inferred from filenames.",
    },
    "telugu_holdout": {
        "description": "Separate Telugu-only group-disjoint holdout with metrics null.",
        "policy": "identity",
        "claims": "No Telugu detection result is claimed; model support is not established.",
    },
    "speaker_disjoint_audio": {
        "description": "Speaker-disjoint audio split; protocol only, no audio model.",
        "policy": "speaker",
        "claims": "No audio deepfake detection claim is made.",
    },
    "audio_video_pair_integrity": {
        "description": "Verify paired audio/video provenance and split membership.",
        "policy": "split_group",
        "claims": "No multimodal detection claim is made.",
    },
}

_HARD_OVERLAP_FIELDS = {
    "identity_id",
    "speaker_id",
    "source_video_id",
    "split_group",
    "file_hash",
}

_PAIR_ID_KEYS = ("av_pair_id", "audio_video_pair_id", "pair_id")


class ProtocolError(ValueError):
    """Raised when a research protocol cannot be prepared safely."""


def _explicit_metadata(record: Mapping[str, Any], keys: Iterable[str]) -> Optional[str]:
    metadata = record.get("metadata", {})
    if not isinstance(metadata, Mapping):
        return None
    for key in keys:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip() and value not in SENTINELS:
            return value
    return None


def _source(record: Mapping[str, Any]) -> str:
    return str(record.get("dataset_source", "UNKNOWN"))


def _files_exist(records: Iterable[Mapping[str, Any]], base_dir: Optional[Path]) -> list[str]:
    if base_dir is None:
        return []
    return [
        str(record["sample_id"])
        for record in records
        if not resolve_file_path(record, base_dir).is_file()
    ]


def _run_split(
    records: list[dict[str, Any]],
    *,
    policy: str,
    seed: int,
    ratios: tuple[float, float, float],
    allow_unknown_groups: bool,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    plan = split_manifest(
        records,
        ratios=ratios,
        seed=seed,
        group_policy=policy,
        allow_unknown_groups=allow_unknown_groups,
    )
    return {name: list(items) for name, items in plan.splits.items()}, plan.report


def _combine_split_report(
    splits: dict[str, list[dict[str, Any]]],
    *,
    scenario: str,
    policy: str,
    seed: int,
    ratios: tuple[float, float, float],
    notes: list[str],
    blockers: list[str],
    warnings: list[str],
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    overlaps = detect_split_overlaps(splits) if not blockers else []
    hard_overlaps = [item for item in overlaps if item["field"] in _HARD_OVERLAP_FIELDS]
    if hard_overlaps:
        blockers.extend(
            "leakage:" + item["message"] for item in hard_overlaps[:10]
        )

    distributions = class_distribution(splits) if splits else {}
    for name, counts in distributions.items():
        if counts["unknown"]:
            blockers.append(f"{name} split contains UNKNOWN labels")
        if counts["real"] == 0 or counts["fake"] == 0:
            blockers.append(
                f"{name} split lacks {'real' if counts['real'] == 0 else 'fake'} samples"
            )

    status = "COMPLETED" if not blockers else "BLOCKED"
    payload: dict[str, Any] = {
        "status": status,
        "scenario": scenario,
        "description": SCENARIO_SPECS[scenario]["description"],
        "group_policy": policy,
        "seed": seed,
        "ratios": dict(zip(("train", "val", "test"), ratios)),
        "sample_ids": {
            name: [str(record["sample_id"]) for record in items]
            for name, items in splits.items()
        },
        "split_counts": {name: len(items) for name, items in splits.items()},
        "class_distribution": distributions,
        "overlap_warnings": overlaps,
        "blockers": sorted(set(blockers)),
        "warnings": sorted(set(warnings)),
        "notes": notes,
        "metrics": None,
        "metrics_note": "This builder prepares a protocol; it does not compute metrics.",
        "claim_scope": SCENARIO_SPECS[scenario]["claims"],
    }
    if extra:
        payload.update(extra)
    return payload


def validate_audio_video_pairs(
    records: Iterable[Mapping[str, Any]],
    *,
    base_dir: Optional[Path] = None,
    check_files: bool = True,
) -> dict[str, Any]:
    """Verify explicit audio-video pairing without inferring modality or labels."""

    normalized = validate_records(records)
    pairs: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    seen_pair_ids: dict[str, str] = {}
    processed_pair_ids: set[str] = set()

    def register_pair(
        pair_id: str,
        audio: Mapping[str, Any],
        video: Mapping[str, Any],
        *,
        explicit_paths: bool,
    ) -> None:
        if pair_id in seen_pair_ids:
            errors.append(f"duplicate audio-video pair id {pair_id}")
            return
        seen_pair_ids[pair_id] = pair_id
        fields = ("label", "manipulation_type", "identity_id", "speaker_id", "original_source_id")
        mismatches = [
            field for field in fields if str(audio.get(field)) != str(video.get(field))
        ]
        if mismatches:
            errors.append(f"{pair_id}: mismatched fields {mismatches}")
        pair: dict[str, Any] = {
            "pair_id": pair_id,
            "audio_sample_id": audio["sample_id"],
            "video_sample_id": video["sample_id"],
            "label": audio.get("label"),
            "manipulation_type": audio.get("manipulation_type"),
            "explicit_paths": explicit_paths,
        }
        if explicit_paths:
            metadata = video.get("metadata", {})
            if not isinstance(metadata, Mapping):
                metadata = {}
            audio_path = metadata.get("audio_path")
            video_path = metadata.get("video_path")
            pair["audio_path"] = str(audio_path)
            pair["video_path"] = str(video_path)
            if check_files:
                for key, value in (("audio_path", audio_path), ("video_path", video_path)):
                    if not isinstance(value, str) or not value.strip():
                        errors.append(f"{pair_id}: {key} is not an explicit path")
                        continue
                    candidate = Path(value).expanduser()
                    resolved = candidate if candidate.is_absolute() else (base_dir or Path.cwd()) / candidate
                    if not resolved.is_file():
                        errors.append(f"{pair_id}: {key} file is missing")
        pairs.append(pair)

    for record in normalized:
        sample_id = str(record["sample_id"])
        metadata = record.get("metadata", {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        pair_id = _explicit_metadata(record, _PAIR_ID_KEYS)

        if record.get("modality") == "multimodal":
            audio_path = _explicit_metadata(record, ("audio_path", "audio_file"))
            video_path = _explicit_metadata(record, ("video_path", "video_file"))
            if not audio_path or not video_path:
                errors.append(f"{sample_id}: multimodal record needs explicit audio_path and video_path")
                continue
            if pair_id is None:
                pair_id = _explicit_metadata(record, ("pair_id", "original_source_id")) or sample_id
            register_pair(pair_id, record, record, explicit_paths=True)
        elif record.get("modality") in {"audio", "video"}:
            if pair_id is None:
                errors.append(f"{sample_id}: audio/video record needs an explicit av_pair_id")
                continue
            if pair_id in processed_pair_ids:
                continue
            processed_pair_ids.add(pair_id)
            grouped: dict[str, dict[str, Any]] = {}
            for candidate in normalized:
                candidate_pair_id = _explicit_metadata(candidate, _PAIR_ID_KEYS)
                if candidate_pair_id == pair_id:
                    grouped[str(candidate.get("modality"))] = candidate
            if "audio" in grouped and "video" in grouped:
                if pair_id not in seen_pair_ids:
                    register_pair(pair_id, grouped["audio"], grouped["video"], explicit_paths=False)
            else:
                errors.append(f"{pair_id}: expected exactly one audio and one video record")

    if not pairs and not errors:
        errors.append("No explicit audio-video pairs were supplied; no integrity check was performed")
    if not errors:
        warnings.append("Pair integrity does not imply a working audio, video or multimodal detector")

    return {
        "status": "BLOCKED" if errors else "COMPLETED",
        "pair_count": len(pairs),
        "pairs": pairs,
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
        "metrics": None,
    }


def prepare_split_scenario(
    records: Iterable[Mapping[str, Any]],
    *,
    scenario: str,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    base_dir: Optional[Path] = None,
    allow_unknown_groups: bool = False,
) -> dict[str, Any]:
    """Prepare one research split scenario from explicit manifest metadata."""

    if scenario not in SCENARIO_SPECS:
        raise ProtocolError(
            f"Unknown scenario {scenario!r}; expected one of {sorted(SCENARIO_SPECS)}"
        )
    normalized = validate_records(records)
    blockers: list[str] = []
    warnings: list[str] = []
    notes: list[str] = [SCENARIO_SPECS[scenario]["description"]]
    policy = str(SCENARIO_SPECS[scenario]["policy"])
    splits: dict[str, list[dict[str, Any]]] = {}
    extra: dict[str, Any] = {}

    if not normalized:
        blockers.append("empty manifest")
        return _combine_split_report(
            splits,
            scenario=scenario,
            policy=policy,
            seed=seed,
            ratios=ratios,
            notes=notes,
            blockers=blockers,
            warnings=warnings,
        )

    missing_files = _files_exist(normalized, base_dir)
    if missing_files:
        blockers.append(f"missing referenced files: {missing_files[:10]}")

    try:
        if scenario == "in_domain":
            splits, report = _run_split(
                normalized,
                policy=policy,
                seed=seed,
                ratios=ratios,
                allow_unknown_groups=allow_unknown_groups,
            )
            extra["split_report"] = report

        elif scenario == "speaker_disjoint_audio":
            audio = [record for record in normalized if record.get("modality") == "audio"]
            if not audio:
                blockers.append("no audio records")
            else:
                missing = [
                    str(record["sample_id"])
                    for record in audio
                    if is_sentinel(record.get("speaker_id"))
                ]
                if missing:
                    blockers.append(f"speaker-disjoint audio requires speaker_id; missing for {missing[:10]}")
                else:
                    splits, report = _run_split(
                        audio,
                        policy=policy,
                        seed=seed,
                        ratios=ratios,
                        allow_unknown_groups=allow_unknown_groups,
                    )
                    extra["split_report"] = report
            notes.append("Audio detection is NOT IMPLEMENTED; this is a protocol only.")

        elif scenario == "telugu_holdout":
            telugu = [record for record in normalized if record.get("language") == TELUGU_LANGUAGE]
            if not telugu:
                blockers.append(f"no records with language={TELUGU_LANGUAGE}")
            else:
                protocol = build_telugu_evaluation_protocol(normalized)
                extra["swecha_policy"] = protocol["swecha_policy"]
                extra["excluded"] = protocol["excluded"]
                eligible_ids = set(protocol["eligible_sample_ids"])
                eligible = [
                    record
                    for record in normalized
                    if str(record["sample_id"]) in eligible_ids
                    and record.get("language") == TELUGU_LANGUAGE
                ]
                if not eligible:
                    blockers.append("Telugu governance protocol produced no eligible records")
                else:
                    splits, report = _run_split(
                        eligible,
                        policy=policy,
                        seed=seed,
                        ratios=ratios,
                        allow_unknown_groups=allow_unknown_groups,
                    )
                    extra["split_report"] = report
            notes.append("metrics remain null; no Telugu model result is claimed.")

        elif scenario == "cross_dataset":
            sources = sorted({_source(record) for record in normalized})
            if len(sources) < 2:
                blockers.append("cross_dataset protocol requires at least two explicit dataset_source values")
            else:
                holdout_source = sources[-1]
                test = [record for record in normalized if _source(record) == holdout_source]
                pool = [record for record in normalized if _source(record) != holdout_source]
                extra["holdout_dataset_source"] = holdout_source
                extra["train_dataset_sources"] = [source for source in sources if source != holdout_source]
                if not test or not pool:
                    blockers.append("cross_dataset holdout or training pool is empty")
                else:
                    try:
                        base_splits, report = _run_split(
                            pool,
                            policy=policy,
                            seed=seed,
                            ratios=ratios,
                            allow_unknown_groups=allow_unknown_groups,
                        )
                    except SplitError as exc:
                        blockers.append(f"training-pool split blocked: {exc}")
                    else:
                        splits = {
                            "train": base_splits["train"],
                            "val": base_splits["val"] + base_splits["test"],
                            "test": test,
                        }
                        extra["split_report"] = report
                        train_sources = {_source(record) for record in splits["train"] + splits["val"]}
                        test_sources = {_source(record) for record in splits["test"]}
                        if train_sources & test_sources:
                            blockers.append("dataset_source overlap between training/validation and test")

        elif scenario == "cross_manipulation":
            fake_types = sorted(
                {
                    str(record["manipulation_type"])
                    for record in normalized
                    if record.get("label") == "fake"
                    and not is_sentinel(record.get("manipulation_type"))
                }
            )
            if len(fake_types) < 2:
                blockers.append(
                    "cross_manipulation protocol requires at least two explicit fake manipulation_type values"
                )
            else:
                holdout_type = fake_types[-1]
                holdout_fakes = [
                    record
                    for record in normalized
                    if record.get("label") == "fake"
                    and str(record.get("manipulation_type")) == holdout_type
                ]
                missing_groups = [
                    str(record["sample_id"])
                    for record in holdout_fakes
                    if group_value(record, "identity") in SENTINELS
                ]
                if missing_groups:
                    blockers.append(
                        "cross_manipulation holdout needs explicit identity groups; missing for "
                        + ", ".join(missing_groups[:10])
                    )
                else:
                    holdout_groups = {
                        group_value(record, "identity") for record in holdout_fakes
                    }
                    test = [
                        record
                        for record in normalized
                        if group_value(record, "identity") in holdout_groups
                    ]
                    pool = [
                        record
                        for record in normalized
                        if group_value(record, "identity") not in holdout_groups
                    ]
                    extra["holdout_manipulation_type"] = holdout_type
                    extra["train_manipulation_types"] = fake_types[:-1]
                    extra["holdout_identity_groups"] = sorted(holdout_groups)
                    if not test or not pool:
                        blockers.append("cross_manipulation holdout or training pool is empty")
                    else:
                        try:
                            base_splits, report = _run_split(
                                pool,
                                policy=policy,
                                seed=seed,
                                ratios=ratios,
                                allow_unknown_groups=allow_unknown_groups,
                            )
                        except SplitError as exc:
                            blockers.append(f"cross-manipulation split blocked: {exc}")
                        else:
                            splits = {
                                "train": base_splits["train"],
                                "val": base_splits["val"] + base_splits["test"],
                                "test": test,
                            }
                            extra["split_report"] = report

        elif scenario == "audio_video_pair_integrity":
            pair_report = validate_audio_video_pairs(
                normalized, base_dir=base_dir, check_files=base_dir is not None
            )
            extra["pair_integrity"] = pair_report
            if pair_report["status"] == "BLOCKED":
                blockers.extend(pair_report["errors"])
            notes.append("Pair integrity is a provenance check, not a detection result.")

    except SplitError as exc:
        blockers.append(f"split blocked: {exc}")

    return _combine_split_report(
        splits,
        scenario=scenario,
        policy=policy,
        seed=seed,
        ratios=ratios,
        notes=notes,
        blockers=blockers,
        warnings=warnings,
        extra=extra,
    )


__all__ = [
    "SCENARIO_SPECS",
    "ProtocolError",
    "prepare_split_scenario",
    "validate_audio_video_pairs",
]
