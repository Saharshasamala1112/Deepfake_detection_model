from pipelines.audio_pipeline import process_audio
from pipelines.document_pipeline import process_document
from pipelines.webcam_pipeline import process_webcam
from system.inference import run_inference


def test_unsupported_modalities_never_return_predictions(tmp_path):
    audio = process_audio(tmp_path / "clip.wav")
    document = process_document(tmp_path / "notes.pdf")
    webcam = process_webcam()

    for result in (audio, document, webcam):
        assert result["status"] == "not_supported"
        assert result["prediction"] is None
        assert result["error_type"] == "not_supported"


def test_cli_dispatcher_reports_unknown_type_without_crashing(tmp_path):
    result = run_inference(str(tmp_path / "archive.zip"), "unknown")
    assert result["status"] == "error"
    assert result["error_type"] == "unsupported"
    assert "dispatch_time_ms" in result
