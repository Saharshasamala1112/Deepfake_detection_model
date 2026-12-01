import { artifactUrl } from "../config";
import ForensicReport from "./ForensicReport";

const percent = (value) =>
  typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "—";

export default function ResultCard({ data, previewUrl = "" }) {
  if (data.status === "error") {
    return (
      <div className="result-card error-card">
        <div className="result-header">
          <h2>Analysis Error</h2>
          <div className="prediction-badge error-badge">ERROR</div>
        </div>
        <p className="error-message">
          <strong>{data.error_type || "error"}:</strong> {data.error}
        </p>
      </div>
    );
  }

  if (data.status === "not_supported" || data.prediction == null) {
    return (
      <div className="result-card">
        <div className="result-header">
          <h2>Capability unavailable</h2>
          <div className="prediction-badge error-badge">NOT SUPPORTED</div>
        </div>
        <p>{data.explanation || "This capability is not implemented in Phase 0."}</p>
      </div>
    );
  }

  const isFake = data.prediction === "FAKE";
  const fakeProbability = data.fake_probability;
  const realProbability = data.real_probability;
  const cam = data.gradcam || data.artifacts?.gradcam?.url;
  const confidence = data.confidence;

  return (
    <div className="result-card">
      <div className="result-header">
        <h2>Analysis Results</h2>
        <div className={`prediction-badge ${isFake ? "fake-badge" : "real-badge"}`}>
          {data.prediction}
        </div>
      </div>

      <div className="result-summary">
        <div className="metric">
          <span className="metric-label">Fake probability</span>
          <span className="metric-value">{percent(fakeProbability)}</span>
        </div>
        <div className="metric">
          <span className="metric-label">Real probability</span>
          <span className="metric-value">{percent(realProbability)}</span>
        </div>
        <div className="metric">
          <span className="metric-label">Confidence in selected class</span>
          <span className="metric-value">{percent(confidence)}</span>
        </div>
        <div className="metric">
          <span className="metric-label">Threshold</span>
          <span className="metric-value">{data.threshold ?? "—"}</span>
        </div>
        <div className="metric">
          <span className="metric-label">Inference time</span>
          <span className="metric-value">
            {typeof data.inference_time_ms === "number"
              ? `${data.inference_time_ms.toFixed(1)} ms`
              : "—"}
          </span>
        </div>
      </div>

      <div className="explanation-section">
        <h3>Explanation</h3>
        <p className="explanation-text">{data.explanation}</p>
        <p className="claim-boundary">
          {data.forensics?.prediction?.status === "SUCCESS"
            ? "The classifier result above is authoritative. Forensic review aids below do not change it."
            : "Forensic report status is recorded separately from the classifier result."}
        </p>
      </div>

      <div className="result-visualizations">
        {previewUrl && (
          <div className="visualization-section">
            <h3>Original image</h3>
            <img src={previewUrl} alt="Original uploaded image" className="gradcam-image" />
          </div>
        )}
        {cam && (
          <div className="visualization-section">
            <h3>Grad-CAM</h3>
            <img src={artifactUrl(cam)} alt="Grad-CAM overlay" className="gradcam-image" />
          </div>
        )}
      </div>

      <details className="technical-details">
        <summary>Technical details</summary>
        <p>Model: {data.model || "—"}</p>
        <p>Checkpoint: {data.checkpoint || "—"}</p>
        <p>Device: {data.device || "—"}</p>
        <p>Input size: {data.input_size?.join(" × ") || "—"}</p>
        <p>Explanation status: {data.explanation_status || "—"}</p>
      </details>

      <ForensicReport result={data} previewUrl={previewUrl} />
    </div>
  );
}
