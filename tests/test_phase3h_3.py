"""Phase 3H.3 temporal localization and suspicious segment decoding tests.

Synthetic tensors only. No dataset is downloaded or registered, no pretrained
weights are fetched, no model is trained and no research result is claimed.
"""

from __future__ import annotations

import pytest
import torch

from core.forensics.localization import (
    localization_capability_report,
    unavailable_localization,
)
from core.forensics.report import build_forensic_report
from core.fusion import fuse_modalities
from core.interfaces.capabilities import CAPABILITIES
from core.interfaces.contracts import EvidenceItem, ModalityResult, validate_evidence_item
from core.models import (
    TemporalGRUConfig,
    TemporalLocalizationConfig,
    TemporalLocalizationError,
    TemporalLocalizationHead,
    TemporalLocalizationModel,
    TemporalTransformerConfig,
    build_temporal_localizer,
    build_temporal_model,
    visual_model_catalog_report,
)
from core.temporal import (
    FrameSamplingConfig,
    SegmentDecoderConfig,
    SegmentDecodingError,
    SuspiciousTemporalSegment,
    TemporalLocalizationResult,
    decode_suspicious_segments,
    plan_frame_indices,
    run_temporal_clip_inference,
    run_temporal_localization_inference,
    sigmoid_score,
    temporal_localization_evidence,
)
from core.video import VideoClip, build_clips

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _transformer_config(**overrides) -> TemporalTransformerConfig:
    values = dict(
        feature_dim=8,
        hidden_dim=8,
        num_heads=2,
        num_layers=1,
        feedforward_dim=16,
        dropout=0.0,
        max_sequence_length=16,
    )
    values.update(overrides)
    return TemporalTransformerConfig(**values)


def _gru_config(**overrides) -> TemporalGRUConfig:
    values = dict(
        feature_dim=8,
        hidden_dim=8,
        num_layers=1,
        dropout=0.0,
        max_sequence_length=16,
    )
    values.update(overrides)
    return TemporalGRUConfig(**values)


def _localizer(
    encoder_id: str = "temporal_transformer_v1",
    *,
    embedding_dim: int = 8,
    **head_overrides,
) -> TemporalLocalizationModel:
    if encoder_id == "temporal_transformer_v1":
        encoder = build_temporal_model(encoder_id, _transformer_config())
    else:
        encoder = build_temporal_model(encoder_id, _gru_config())
    values = dict(
        embedding_dim=embedding_dim,
        hidden_dim=8,
        dropout=0.0,
        max_sequence_length=16,
    )
    values.update(head_overrides)
    return TemporalLocalizationModel(
        encoder, TemporalLocalizationConfig(**values)
    )


def _make_clip(frames: int = 4, *, stride: int = 4) -> VideoClip:
    indices = tuple(stride * offset for offset in range(frames))
    timestamps = tuple(round(0.25 * index, 6) for index in indices)
    return VideoClip(
        clip_id="CLIP_TEST_0",
        source_video_id="VIDEO_TEST",
        source_file_hash="a" * 64,
        frame_indices=indices,
        timestamps_seconds=timestamps,
        start_seconds=timestamps[0],
        end_seconds=timestamps[-1],
        frame_count=frames,
        clip_length=frames,
        stride=stride,
        complete=True,
        sampling_config_hash="s",
        preprocessing_config_hash="p",
    )


# ---------------------------------------------------------------------------
# Localization head and model
# ---------------------------------------------------------------------------


def test_localization_head_output_shape_for_batches_and_lengths():
    head = TemporalLocalizationHead(
        TemporalLocalizationConfig(embedding_dim=8, hidden_dim=8, dropout=0.0)
    )
    for batch, length in ((1, 1), (2, 5), (3, 7)):
        output = head(torch.randn(batch, length, 8))
        assert output.shape == (batch, length, 1)


def test_localization_head_rejects_invalid_shapes_and_types():
    head = TemporalLocalizationHead(
        TemporalLocalizationConfig(embedding_dim=8, hidden_dim=8, dropout=0.0)
    )
    with pytest.raises(TemporalLocalizationError):
        head(torch.randn(2, 8))  # missing temporal axis
    with pytest.raises(TemporalLocalizationError):
        head(torch.randn(2, 5, 7))  # embedding dim mismatch
    with pytest.raises(TemporalLocalizationError):
        head(torch.randn(0, 5, 8))  # empty batch
    with pytest.raises(TemporalLocalizationError):
        head(torch.randn(2, 0, 8))  # empty sequence
    with pytest.raises(TypeError):
        head([1, 2, 3])  # type: ignore[arg-type]


def test_localization_head_rejects_integer_dtype():
    head = TemporalLocalizationHead(
        TemporalLocalizationConfig(embedding_dim=8, hidden_dim=8, dropout=0.0)
    )
    with pytest.raises(TemporalLocalizationError):
        head(torch.ones(1, 3, 8, dtype=torch.int64))


def test_localization_head_rejects_nan_and_infinity():
    head = TemporalLocalizationHead(
        TemporalLocalizationConfig(embedding_dim=8, hidden_dim=8, dropout=0.0)
    )
    for bad in (float("nan"), float("inf"), float("-inf")):
        values = torch.randn(1, 3, 8)
        values[0, 1, 1] = bad
        with pytest.raises(TemporalLocalizationError):
            head(values)


def test_localization_head_rejects_bad_masks():
    head = TemporalLocalizationHead(
        TemporalLocalizationConfig(embedding_dim=8, hidden_dim=8, dropout=0.0)
    )
    x = torch.randn(2, 5, 8)
    with pytest.raises(TemporalLocalizationError):
        head(x, mask=torch.ones(2, 5))  # not boolean
    with pytest.raises(TemporalLocalizationError):
        head(x, mask=torch.ones(2, 4, dtype=torch.bool))  # wrong shape
    with pytest.raises(TemporalLocalizationError):
        head(x, mask=torch.zeros(2, 5, dtype=torch.bool))  # all-padding rows


def test_localization_head_zeroes_padded_positions():
    torch.manual_seed(0)
    head = TemporalLocalizationHead(
        TemporalLocalizationConfig(embedding_dim=8, hidden_dim=8, dropout=0.0)
    )
    head.eval()
    mask = torch.tensor([[True, False, True, False]])
    output = head(torch.randn(1, 4, 8), mask=mask)
    assert torch.equal(output[0, 1], torch.zeros(1))
    assert torch.equal(output[0, 3], torch.zeros(1))
    assert torch.isfinite(output).all()


def test_localization_head_padded_invariance():
    torch.manual_seed(1)
    head = TemporalLocalizationHead(
        TemporalLocalizationConfig(embedding_dim=8, hidden_dim=8, dropout=0.0)
    )
    head.eval()
    short = torch.randn(1, 3, 8)
    padded = torch.cat([short, torch.randn(1, 2, 8)], dim=1)
    mask = torch.tensor([[True, True, True, False, False]])
    with torch.inference_mode():
        expected = head(short)
        actual = head(padded, mask=mask)
    assert torch.allclose(expected, actual[:, :3], atol=1e-6)


def test_localization_config_validation():
    with pytest.raises(ValueError):
        TemporalLocalizationConfig(model_id="")
    with pytest.raises(ValueError):
        TemporalLocalizationConfig(version=" ")
    with pytest.raises(ValueError):
        TemporalLocalizationConfig(embedding_dim=0)
    with pytest.raises(ValueError):
        TemporalLocalizationConfig(hidden_dim=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TemporalLocalizationConfig(dropout=1.0)
    with pytest.raises(ValueError):
        TemporalLocalizationConfig(max_sequence_length=0)


def test_localization_config_to_dict_is_explicit():
    payload = TemporalLocalizationConfig().to_dict()
    assert payload["model_id"] == "temporal_localizer_v1"
    assert payload["version"] == "1.0.0"
    assert payload["embedding_dim"] == 256


@pytest.mark.parametrize(
    "encoder_id", ["temporal_transformer_v1", "temporal_gru_v1"]
)
def test_localizer_supports_transformer_and_gru_encoders(encoder_id):
    torch.manual_seed(2)
    model = _localizer(encoder_id)
    model.eval()
    output = model.localize(torch.randn(2, 5, 8))
    assert output.frame_logits.shape == (2, 5, 1)
    assert output.frame_scores.shape == (2, 5, 1)
    assert output.valid_frame_mask.shape == (2, 5)
    assert output.clip_logits is not None
    assert output.clip_logits.shape == (2, 1)


@pytest.mark.parametrize(
    "encoder_id", ["temporal_transformer_v1", "temporal_gru_v1"]
)
def test_localizer_clip_level_output_is_unchanged(encoder_id):
    torch.manual_seed(3)
    model = _localizer(encoder_id)
    model.eval()
    x = torch.randn(2, 5, 8)
    with torch.inference_mode():
        expected = model.encoder.forward_features(x)
        forwarded = model.forward_features(x)
        plain = model(x)
        localized = model.localize(x)
    assert torch.equal(forwarded.logits, expected.logits)
    assert torch.equal(plain, expected.logits)
    assert torch.equal(localized.clip_logits, expected.logits)


def test_localizer_frame_scores_are_sigmoid_of_logits():
    torch.manual_seed(4)
    model = _localizer("temporal_gru_v1")
    model.eval()
    output = model.localize(torch.randn(2, 4, 8))
    assert torch.allclose(output.frame_scores, torch.sigmoid(output.frame_logits))
    # Higher logits mean stronger FAKE-related evidence: the score is monotone.
    assert sigmoid_score(-2.0) < sigmoid_score(0.0) < sigmoid_score(2.0)


def test_localizer_masks_padded_frames():
    model = _localizer()
    model.eval()
    mask = torch.tensor([[True, True, False, False, False]])
    output = model.localize(torch.randn(1, 5, 8), mask=mask)
    assert torch.equal(output.frame_logits[0, 2:, 0], torch.zeros(3))
    assert output.valid_frame_mask.tolist() == [
        [True, True, False, False, False]
    ]


@pytest.mark.parametrize(
    "encoder_id", ["temporal_transformer_v1", "temporal_gru_v1"]
)
def test_localizer_padding_invariance(encoder_id):
    torch.manual_seed(5)
    model = _localizer(encoder_id)
    model.eval()
    short = torch.randn(1, 3, 8)
    padded = torch.cat([short, torch.randn(1, 2, 8)], dim=1)
    mask = torch.tensor([[True, True, True, False, False]])
    with torch.inference_mode():
        expected = model.localize(short).frame_logits
        actual = model.localize(padded, mask=mask).frame_logits
    assert torch.allclose(expected, actual[:, :3], atol=1e-6)


def test_localizer_rejects_empty_and_all_padding_sequences():
    model = _localizer()
    model.eval()
    with pytest.raises(ValueError):
        model.localize(torch.randn(1, 0, 8))
    with pytest.raises(ValueError):
        model.localize(
            torch.randn(1, 4, 8), mask=torch.zeros(1, 4, dtype=torch.bool)
        )
    with pytest.raises(ValueError):
        model.localize(torch.randn(1, 4, 7))  # feature dim mismatch


def test_localizer_gradient_propagation_without_training():
    torch.manual_seed(6)
    model = _localizer()
    x = torch.randn(1, 4, 8, requires_grad=True)
    output = model.localize(x)
    loss = output.frame_logits.sum() + output.clip_logits.sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None for p in model.head.parameters())


def test_build_temporal_localizer_infers_embedding_dim():
    transformer = build_temporal_localizer(
        "temporal_transformer_v1", encoder_config=_transformer_config()
    )
    assert transformer.config.embedding_dim == 8
    gru_bidirectional = build_temporal_localizer(
        "temporal_gru_v1", encoder_config=_gru_config(bidirectional=True)
    )
    assert gru_bidirectional.config.embedding_dim == 16


def test_localizer_rejects_head_dimension_mismatch():
    encoder = build_temporal_model(
        "temporal_transformer_v1", _transformer_config()
    )
    model = TemporalLocalizationModel(
        encoder,
        TemporalLocalizationConfig(embedding_dim=4, hidden_dim=8, dropout=0.0),
    )
    with pytest.raises(TemporalLocalizationError):
        model.localize(torch.randn(1, 3, 8))


def test_localizer_describe_reports_identity_and_boundary():
    model = _localizer()
    payload = model.describe()
    assert payload["model_id"] == "temporal_localizer_v1"
    assert payload["version"] == "1.0.0"
    assert payload["encoder_model_id"] == "temporal_transformer_v1"
    assert "unchanged" in payload["clip_classification"]


# ---------------------------------------------------------------------------
# Segment decoder
# ---------------------------------------------------------------------------


def test_decoder_returns_no_segments_below_threshold():
    segments = decode_suspicious_segments(
        [-5.0, -1.0, -0.5],
        frame_indices=[0, 4, 8],
        config=SegmentDecoderConfig(score_threshold=0.5),
    )
    assert segments == ()


def test_decoder_one_suspicious_frame():
    segments = decode_suspicious_segments(
        [5.0, -5.0],
        frame_indices=[10, 14],
        timestamps_seconds=[1.0, 1.4],
    )
    assert len(segments) == 1
    segment = segments[0]
    assert segment.segment_id == "SEG_0000"
    assert segment.frame_indices == (10,)
    assert segment.start_frame_index == segment.end_frame_index == 10
    assert segment.duration_seconds == 0.0
    assert segment.status == "COMPLETE"


def test_decoder_consecutive_frames_form_one_segment():
    segments = decode_suspicious_segments(
        [5.0, 5.0, 5.0, -5.0],
        frame_indices=[0, 4, 8, 12],
        timestamps_seconds=[0.0, 0.4, 0.8, 1.2],
    )
    assert len(segments) == 1
    assert segments[0].frame_indices == (0, 4, 8)
    assert segments[0].valid_frame_count == 3
    assert segments[0].duration_seconds == 0.8


def test_decoder_multiple_independent_segments():
    segments = decode_suspicious_segments(
        [5.0, -5.0, 5.0, 5.0, -5.0, 5.0],
        frame_indices=[0, 4, 8, 12, 16, 20],
        timestamps_seconds=[0.0, 0.4, 0.8, 1.2, 1.6, 2.0],
    )
    assert [segment.frame_indices for segment in segments] == [
        (0,),
        (8, 12),
        (20,),
    ]
    assert [segment.segment_id for segment in segments] == [
        "SEG_0000",
        "SEG_0001",
        "SEG_0002",
    ]


def test_decoder_gap_based_merging():
    logits = [5.0, -5.0, 5.0]
    indices = [0, 1, 2]
    strict = decode_suspicious_segments(logits, frame_indices=indices)
    assert len(strict) == 2
    merged = decode_suspicious_segments(
        logits,
        frame_indices=indices,
        config=SegmentDecoderConfig(max_gap_positions=1),
    )
    assert len(merged) == 1
    assert merged[0].frame_indices == (0, 2)
    assert merged[0].valid_frame_count == 2


def test_decoder_min_frames_filter():
    logits = [5.0, -5.0, 5.0, -5.0, 5.0]
    indices = [0, 1, 2, 3, 4]
    assert (
        decode_suspicious_segments(
            logits, frame_indices=indices, config=SegmentDecoderConfig(min_frames=2)
        )
        == ()
    )
    assert (
        len(
            decode_suspicious_segments(
                logits,
                frame_indices=indices,
                config=SegmentDecoderConfig(min_frames=1),
            )
        )
        == 3
    )


def test_decoder_min_duration_filter_uses_real_timestamps():
    # Irregular sampling: two-frame spans differ despite equal frame counts.
    segments = decode_suspicious_segments(
        [5.0, 5.0, -5.0, 5.0, 5.0],
        frame_indices=[0, 1, 2, 3, 10],
        timestamps_seconds=[0.0, 0.1, 0.2, 1.0, 2.0],
        config=SegmentDecoderConfig(min_duration_seconds=0.5),
    )
    assert len(segments) == 1
    assert segments[0].frame_indices == (3, 10)
    assert segments[0].duration_seconds == 1.0


def test_decoder_threshold_boundary_is_inclusive():
    # A raw logit of 0.0 maps to an uncalibrated score of exactly 0.5.
    assert len(
        decode_suspicious_segments(
            [0.0], frame_indices=[0], config=SegmentDecoderConfig(score_threshold=0.5)
        )
    ) == 1
    assert (
        decode_suspicious_segments(
            [0.0],
            frame_indices=[0],
            config=SegmentDecoderConfig(score_threshold=0.5 + 1e-9),
        )
        == ()
    )


def test_decoder_preserves_frame_indices_and_maps_timestamps():
    segments = decode_suspicious_segments(
        [5.0, 5.0],
        frame_indices=[100, 160],
        timestamps_seconds=[4.0, 6.4],
    )
    segment = segments[0]
    assert segment.frame_indices == (100, 160)
    assert segment.timestamps_seconds == (4.0, 6.4)
    assert segment.start_timestamp_seconds == 4.0
    assert segment.end_timestamp_seconds == 6.4
    assert segment.start_frame_index == 100
    assert segment.end_frame_index == 160


def test_decoder_ignores_padded_frames():
    segments = decode_suspicious_segments(
        [5.0, 5.0, 100.0, 5.0],
        frame_indices=[0, 4, 8, 12],
        timestamps_seconds=[0.0, 0.4, 0.8, 1.2],
        mask=[True, True, False, True],
    )
    assert len(segments) == 1
    assert segments[0].frame_indices == (0, 4, 12)
    # A padded-only candidate produces nothing.
    assert (
        decode_suspicious_segments(
            [100.0], frame_indices=[0], mask=[False]
        )
        == ()
    )


def test_decoder_handles_incomplete_final_clip():
    # Final clip shorter than the nominal clip length; no stride assumption.
    segments = decode_suspicious_segments(
        [-5.0, -5.0, 5.0],
        frame_indices=[0, 4, 8],
        timestamps_seconds=[0.0, 0.4, 0.8],
    )
    assert len(segments) == 1
    assert segments[0].end_frame_index == 8


def test_decoder_is_deterministic():
    kwargs = dict(
        frame_indices=[0, 4, 8, 12],
        timestamps_seconds=[0.0, 0.4, 0.8, 1.2],
        config=SegmentDecoderConfig(max_gap_positions=1),
    )
    first = decode_suspicious_segments([5.0, -5.0, 5.0, 5.0], **kwargs)
    second = decode_suspicious_segments([5.0, -5.0, 5.0, 5.0], **kwargs)
    assert first == second
    assert [segment.to_dict() for segment in first] == [
        segment.to_dict() for segment in second
    ]


def test_decoder_empty_inputs_return_empty():
    assert decode_suspicious_segments([], frame_indices=[]) == ()
    assert (
        decode_suspicious_segments([5.0], frame_indices=[0], mask=[False]) == ()
    )


def test_decoder_rejects_length_mismatches():
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments([5.0], frame_indices=[])
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments(
            [5.0], frame_indices=[0], timestamps_seconds=[]
        )
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments(
            [5.0], frame_indices=[0], mask=[True, False]
        )


def test_decoder_rejects_non_increasing_frame_indices():
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments([5.0, 5.0], frame_indices=[4, 4])
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments([5.0, 5.0], frame_indices=[8, 4])


def test_decoder_rejects_unsorted_timestamps():
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments(
            [5.0, 5.0],
            frame_indices=[0, 4],
            timestamps_seconds=[1.0, 0.5],
        )


def test_decoder_rejects_nan_inf_and_non_numeric_logits():
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(SegmentDecodingError):
            decode_suspicious_segments([bad], frame_indices=[0])
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments(["high"], frame_indices=[0])  # type: ignore[list-item]


def test_decoder_rejects_non_boolean_mask():
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments([5.0], frame_indices=[0], mask=[1])  # type: ignore[list-item]


def test_decoder_requires_timestamps_for_min_duration():
    with pytest.raises(SegmentDecodingError):
        decode_suspicious_segments(
            [5.0, 5.0],
            frame_indices=[0, 4],
            config=SegmentDecoderConfig(min_duration_seconds=0.1),
        )


def test_decoder_partial_timestamps_are_reported_not_invented():
    segments = decode_suspicious_segments(
        [5.0, 5.0],
        frame_indices=[0, 4],
        timestamps_seconds=[0.0, None],
    )
    assert segments[0].status == "PARTIAL_TIMESTAMPS"
    assert segments[0].duration_seconds is None
    assert segments[0].timestamps_seconds == (0.0, None)


def test_decoder_accepts_tensor_logits_and_mask():
    logits = torch.tensor([[5.0], [-5.0], [5.0]])
    mask = torch.tensor([True, True, True])
    segments = decode_suspicious_segments(
        logits, frame_indices=[0, 4, 8], mask=mask
    )
    assert [segment.frame_indices for segment in segments] == [(0,), (8,)]
    flat = decode_suspicious_segments(
        torch.tensor([5.0, -5.0]), frame_indices=[0, 4]
    )
    assert len(flat) == 1


def test_decoder_config_validation():
    for bad in (
        dict(score_threshold=-0.1),
        dict(score_threshold=1.5),
        dict(score_threshold=float("nan")),
        dict(min_frames=0),
        dict(max_gap_positions=-1),
        dict(min_duration_seconds=-0.1),
    ):
        with pytest.raises(ValueError):
            SegmentDecoderConfig(**bad)


def test_segment_to_dict_reports_explicit_conventions():
    segment = decode_suspicious_segments(
        [5.0, 5.0], frame_indices=[0, 4], timestamps_seconds=[0.0, 0.4]
    )[0]
    payload = segment.to_dict()
    assert payload["interval_convention"] == "inclusive_frame_timestamps"
    assert payload["mean_raw_logit"] == 5.0
    assert payload["max_uncalibrated_score"] == round(sigmoid_score(5.0), 6)
    assert payload["decoder_config"]["threshold_space"] == (
        "uncalibrated_sigmoid_score"
    )
    assert "calibrated" in payload["claim_boundary"]


def test_segment_structure_validation():
    with pytest.raises(ValueError):
        SuspiciousTemporalSegment(
            segment_id="SEG_0000",
            start_frame_index=1,
            end_frame_index=4,
            frame_indices=(0, 4),
            timestamps_seconds=(0.0, 0.4),
            start_timestamp_seconds=0.0,
            end_timestamp_seconds=0.4,
            valid_frame_count=2,
            mean_raw_logit=5.0,
            max_raw_logit=5.0,
            mean_uncalibrated_score=0.99,
            max_uncalibrated_score=0.99,
            score_threshold=0.5,
            decoder_config={},
        )


# ---------------------------------------------------------------------------
# Localization inference interface
# ---------------------------------------------------------------------------


def test_inference_success_preserves_clip_metadata():
    torch.manual_seed(10)
    model = _localizer("temporal_gru_v1")
    model.eval()
    clip = _make_clip()
    result = run_temporal_localization_inference(
        model,
        torch.randn(1, 4, 8),
        clip=clip,
        decoder_config=SegmentDecoderConfig(score_threshold=0.0),
    )
    assert result.status == "SUCCESS"
    assert result.clip_id == "CLIP_TEST_0"
    assert result.video_id == "VIDEO_TEST"
    assert result.frame_indices == clip.frame_indices
    assert result.timestamps_seconds == clip.timestamps_seconds
    assert result.sequence_mask == (True,) * 4
    assert result.temporal_feature_dim == 8
    assert result.clip_logit is not None
    assert 0.0 <= result.clip_fake_probability <= 1.0
    assert len(result.segments) == 1
    assert result.segments[0].frame_indices == clip.frame_indices
    assert result.decoder_config["score_threshold"] == 0.0


def test_inference_unavailable_model_returns_not_supported():
    result = run_temporal_localization_inference(
        None,
        torch.randn(1, 3, 8),
        frame_indices=[0, 4, 8],
        timestamps_seconds=[0.0, 0.4, 0.8],
    )
    assert result.status == "NOT_SUPPORTED"
    assert result.frame_logits == ()
    assert result.frame_scores == ()
    assert result.segments == ()
    assert result.clip_logit is None
    assert result.error
    assert result.frame_indices == (0, 4, 8)


def test_inference_encoder_without_localization_head_is_not_supported():
    encoder = build_temporal_model("temporal_gru_v1", _gru_config())
    result = run_temporal_localization_inference(
        encoder,
        torch.randn(1, 3, 8),
        frame_indices=[0, 4, 8],
        timestamps_seconds=[0.0, 0.4, 0.8],
    )
    assert result.status == "NOT_SUPPORTED"
    assert result.frame_logits == ()


def test_inference_rejects_invalid_feature_shapes():
    model = _localizer()
    clip = _make_clip()
    assert (
        run_temporal_localization_inference(
            model, torch.randn(2, 4, 8), clip=clip
        ).status
        == "INVALID_INPUT"
    )
    assert (
        run_temporal_localization_inference(
            model, torch.randn(4), clip=clip
        ).status
        == "INVALID_INPUT"
    )
    assert (
        run_temporal_localization_inference(
            model, [[0.0] * 8] * 4, clip=clip  # type: ignore[arg-type]
        ).status
        == "INVALID_INPUT"
    )


def test_inference_rejects_metadata_length_mismatch():
    model = _localizer()
    result = run_temporal_localization_inference(
        model,
        torch.randn(1, 4, 8),
        frame_indices=[0, 4, 8],
        timestamps_seconds=[0.0, 0.4, 0.8],
    )
    assert result.status == "INVALID_INPUT"
    assert "frame_indices" in (result.error or "")
    # Inconsistent metadata is never echoed back as an aligned result.
    assert result.frame_indices == ()
    assert result.timestamps_seconds == ()
    second = run_temporal_localization_inference(
        model,
        torch.randn(1, 4, 8),
        frame_indices=[0, 4, 8, 12],
        timestamps_seconds=[0.0],
    )
    assert second.status == "INVALID_INPUT"
    assert "timestamps_seconds" in (second.error or "")
    assert second.frame_indices == ()


def test_inference_is_deterministic_and_uses_eval_mode():
    torch.manual_seed(11)
    model = _localizer()
    model.train()
    features = torch.randn(1, 4, 8)
    clip = _make_clip()
    first = run_temporal_localization_inference(model, features.clone(), clip=clip)
    second = run_temporal_localization_inference(model, features.clone(), clip=clip)
    assert first.status == second.status == "SUCCESS"
    assert first.frame_logits == second.frame_logits
    assert model.training is False


def test_inference_padded_positions_have_no_scores():
    model = _localizer()
    mask = torch.tensor([[True, True, False, False]])
    result = run_temporal_localization_inference(
        model,
        torch.randn(1, 4, 8),
        clip=_make_clip(),
        mask=mask,
        decoder_config=SegmentDecoderConfig(score_threshold=0.0),
    )
    assert result.status == "SUCCESS"
    assert result.sequence_mask == (True, True, False, False)
    assert result.frame_logits[2:] == (None, None)
    assert result.frame_scores[2:] == (None, None)
    assert result.segments[0].frame_indices == (0, 4)


def test_inference_returns_no_segments_with_unreachable_threshold():
    model = _localizer()
    result = run_temporal_localization_inference(
        model,
        torch.randn(1, 4, 8),
        clip=_make_clip(),
        decoder_config=SegmentDecoderConfig(score_threshold=1.0),
    )
    assert result.status == "SUCCESS"
    assert result.segments == ()


def test_inference_result_to_dict_schema():
    model = _localizer()
    result = run_temporal_localization_inference(
        model, torch.randn(1, 4, 8), clip=_make_clip()
    )
    payload = result.to_dict()
    assert payload["schema"] == "indicdeepguard_temporal_localization_v1"
    assert payload["status"] == "SUCCESS"
    assert len(payload["frame_indices"]) == 4
    assert payload["claim_boundary"]


def test_inference_result_rejects_evidence_on_failure():
    with pytest.raises(ValueError):
        TemporalLocalizationResult(
            status="NOT_SUPPORTED",
            clip_id=None,
            video_id=None,
            frame_indices=(0,),
            timestamps_seconds=(0.0,),
            sequence_mask=(True,),
            frame_logits=(0.5,),
            frame_scores=(0.6,),
            clip_logit=None,
            clip_fake_probability=None,
            segments=(),
            model_id=None,
            model_version=None,
            model_config={},
            decoder_config={},
            temporal_feature_dim=8,
        )


def test_inference_result_rejects_unknown_status():
    with pytest.raises(ValueError):
        TemporalLocalizationResult(
            status="MAYBE",
            clip_id=None,
            video_id=None,
            frame_indices=(),
            timestamps_seconds=(),
            sequence_mask=(),
            frame_logits=(),
            frame_scores=(),
            clip_logit=None,
            clip_fake_probability=None,
            segments=(),
            model_id=None,
            model_version=None,
            model_config={},
            decoder_config={},
            temporal_feature_dim=None,
        )


# ---------------------------------------------------------------------------
# Additive evidence adapter (canonical schema unchanged)
# ---------------------------------------------------------------------------


def _successful_localization(*, threshold: float = 0.0):
    model = _localizer("temporal_gru_v1")
    model.eval()
    return run_temporal_localization_inference(
        model,
        torch.randn(1, 4, 8),
        clip=_make_clip(),
        decoder_config=SegmentDecoderConfig(score_threshold=threshold),
    )


def test_evidence_adapter_maps_segments_into_existing_contract():
    result = _successful_localization()
    items = temporal_localization_evidence(result)
    segment_items = [item for item in items if item.kind == "frame_timestamp"]
    assert len(segment_items) == len(result.segments) == 1
    item = segment_items[0]
    assert item.interval is not None
    assert item.interval[0] < item.interval[1]
    assert item.frame_index == 0
    assert item.score is None
    assert validate_evidence_item(item) == []
    limitations = [entry for entry in items if entry.kind == "limitation"]
    assert len(limitations) == 1
    assert validate_evidence_item(limitations[0]) == []


def test_evidence_adapter_feeds_canonical_schema_unchanged():
    result = _successful_localization()
    items = temporal_localization_evidence(result)
    image = ModalityResult(
        modality="image",
        status="SUCCESS",
        prediction="FAKE",
        fake_probability=0.8,
        confidence=0.8,
        model_name="SYNTHETIC_CALLER_SUPPLIED",
    )
    fused = fuse_modalities([image])
    report = build_forensic_report(fused, [image], items)
    payload = report.to_dict()
    assert payload["schema"] == "indicdeepguard_forensic_evidence_v1"
    kinds = [entry["kind"] for entry in payload["evidence"]]
    assert "frame_timestamp" in kinds
    assert "limitation" in kinds


def test_evidence_adapter_single_frame_has_no_interval():
    model = _localizer("temporal_gru_v1")
    model.eval()
    result = run_temporal_localization_inference(
        model,
        torch.randn(1, 1, 8),
        clip=_make_clip(frames=1),
        decoder_config=SegmentDecoderConfig(score_threshold=0.0),
    )
    items = temporal_localization_evidence(result)
    assert items[0].interval is None
    assert items[0].frame_index == 0


def test_evidence_adapter_empty_without_segments():
    result = _successful_localization(threshold=1.0)
    assert result.segments == ()
    assert temporal_localization_evidence(result) == ()


def test_evidence_adapter_rejects_non_result():
    with pytest.raises(ValueError):
        temporal_localization_evidence({"status": "SUCCESS"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Regression tests
# ---------------------------------------------------------------------------


def test_regression_phase3h1_clip_construction():
    config = FrameSamplingConfig(max_frames=5)
    indices = plan_frame_indices(40, config=config)
    assert indices == plan_frame_indices(40, config=config)
    frames = [(index, round(index / 10.0, 6)) for index in indices]
    clips = build_clips(
        frames,
        source_video_id="VIDEO_REGRESSION",
        source_file_hash=None,
        sampling_config=config,
        clip_length=3,
        stride=3,
    )
    assert clips
    assert all(clip.source_video_id == "VIDEO_REGRESSION" for clip in clips)
    assert clips[0].frame_indices == tuple(index for index, _ in frames[:3])


def test_regression_phase3h2_clip_inference_still_works():
    encoder = build_temporal_model("temporal_gru_v1", _gru_config())
    result = run_temporal_clip_inference(encoder, torch.randn(1, 4, 8))
    assert result.status == "SUCCESS"
    assert result.logit is not None


def test_regression_phase3e_localization_contract_unchanged():
    report = localization_capability_report()
    assert report["schema"] == "indicdeepguard_localization_capability_v1"
    assert (
        report["model_generated_localization"]["implementation_status"]
        == "NOT IMPLEMENTED"
    )
    assert (
        report["model_generated_localization"]["runtime_status"] == "UNAVAILABLE"
    )
    assert (
        report["ground_truth_mask_generation"]["runtime_status"] == "UNAVAILABLE"
    )
    unavailable = unavailable_localization("no localization model")
    assert unavailable.status == "UNAVAILABLE"
    assert unavailable.mask is None
    assert unavailable.regions == ()


def test_regression_model_catalog_and_capabilities():
    entries = visual_model_catalog_report()["entries"]
    assert "temporal_transformer_v1" in entries
    assert "temporal_gru_v1" in entries
    declaration = CAPABILITIES["video_temporal_model"]
    assert declaration.implementation_status == "IMPLEMENTED AND TESTED"
    assert declaration.runtime_status == "NOT_SUPPORTED"
    assert "audio_spoof_detection" in CAPABILITIES


def test_regression_evidence_item_contract():
    item = EvidenceItem(
        kind="frame_timestamp",
        modality="video",
        description="Caller-supplied frame timestamp",
        frame_index=12,
        timestamp_seconds=0.48,
        interval=(0.4, 0.6),
        provenance="ANNOTATOR_FIXTURE",
    )
    assert validate_evidence_item(item) == []
    with pytest.raises(ValueError):
        EvidenceItem(
            kind="frame_timestamp",
            modality="video",
            description="Invalid interval",
            interval=(0.6, 0.4),
            provenance="ANNOTATOR_FIXTURE",
        )


def test_regression_image_pipeline_importable():
    from pipelines.image_pipeline import process_image

    assert callable(process_image)
