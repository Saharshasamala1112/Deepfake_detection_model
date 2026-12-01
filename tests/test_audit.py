import copy
import json

from data_engineering.audit import audit_manifest, write_json_report, write_markdown_report
from data_engineering.manifest import UNKNOWN


def test_audit_reports_quality_problems_and_writes_both_formats(synthetic_manifest, tmp_path):
    base, records = synthetic_manifest
    records = copy.deepcopy(records[:8])

    records[0]["file_path"] = "missing.png"
    duplicate = copy.deepcopy(records[1])
    duplicate["sample_id"] = "SYN_DUP_HASH"
    records.append(duplicate)

    records[2].update(
        label=UNKNOWN,
        dataset_source=UNKNOWN,
        original_source_id=UNKNOWN,
        license=UNKNOWN,
        consent_status=UNKNOWN,
    )
    records[3]["metadata"]["split"] = "train"
    records[4]["metadata"]["split"] = "val"
    records[4]["identity_id"] = records[3]["identity_id"]
    records[5]["metadata"]["full_name"] = "RAW_PERSONAL_NAME"

    report = audit_manifest(records, base_dir=base, check_files=True)

    assert report["total_records_read"] == len(records)
    assert report["invalid_records"] == 1
    assert report["label_distribution"]["fake"] > 0
    assert report["modality_distribution"]["image"] > 0
    assert report["dataset_source_distribution"]
    assert report["language_distribution"]["te"] > 0
    assert report["missing_files"]
    assert report["duplicate_files"]
    assert report["missing_labels"]
    assert report["missing_provenance"]
    assert report["missing_license"]
    assert report["missing_consent"]
    assert any(item["field"] == "identity_id" for item in report["split_overlap_warnings"])

    json_path = write_json_report(report, tmp_path / "audit.json")
    markdown_path = write_markdown_report(report, tmp_path / "audit.md")

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["total_records_read"] == len(records)
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "RAW_PERSONAL_NAME" not in markdown
    assert "Label distribution" in markdown
