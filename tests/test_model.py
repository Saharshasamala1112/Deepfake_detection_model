import torch

from core.model import DeepfakeModel, logits_to_fake_probability


def test_model_output_shape_and_probability_range():
    model = DeepfakeModel(pretrained=False)
    model.eval()
    batch = torch.randn(1, 3, 128, 128)

    with torch.inference_mode():
        logits = model(batch)
        probabilities = logits_to_fake_probability(logits)

    assert tuple(logits.shape) == (1, 1)
    assert tuple(probabilities.shape) == (1,)
    assert 0.0 <= float(probabilities[0]) <= 1.0


def test_model_rejects_wrong_input_rank():
    model = DeepfakeModel(pretrained=False)
    import pytest

    with pytest.raises(ValueError):
        model(torch.randn(3, 128, 128))
