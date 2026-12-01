"""Human-readable explanation for Phase 0 result dictionaries."""

from __future__ import annotations

from typing import Any, Mapping


def explain(result: Mapping[str, Any]) -> str:
    if result.get("error"):
        return f"Analysis failed ({result.get('error_type', 'error')}): {result['error']}"

    status = result.get("status")
    if status == "not_supported":
        return str(
            result.get(
                "explanation",
                "This capability is not implemented in Phase 0.",
            )
        )

    prediction = result.get("prediction")
    if prediction not in {"REAL", "FAKE"}:
        return "No model-based prediction is available for this input."

    fake_probability = result.get("fake_probability")
    threshold = result.get("threshold", 0.5)
    confidence = result.get("confidence")
    model = result.get("model", "unknown model")

    if fake_probability is None:
        return "Model result did not include a fake probability."

    details = [
        f"{model} classified this input as {prediction} using a threshold of {threshold:.3f}.",
        f"Sigmoid fake probability: {float(fake_probability):.3f}; real probability: {1.0 - float(fake_probability):.3f}.",
    ]
    if confidence is not None:
        details.append(f"Confidence in the selected class: {float(confidence):.3f}.")
    if result.get("explanation_status") == "generated":
        details.append("A Grad-CAM artifact was generated from the visual model.")
    elif result.get("explanation_status") == "unavailable":
        details.append("Grad-CAM was unavailable; the prediction itself is still model-based.")
    return " ".join(details)


__all__ = ["explain"]
