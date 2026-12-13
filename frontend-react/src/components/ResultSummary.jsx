import Icon from "./Icon";
import { StatusPill, KeyValue, Alert } from "./ui";
import ScoreDial from "./ScoreDial";
import { formatFixed, formatMs, shortHash } from "../lib/format";

const predictionTone = (prediction) =>
  prediction === "FAKE" ? "danger" : prediction === "REAL" ? "success" : "warning";

export function PredictionBadge({ prediction }) {
  return (
    <span className={`prediction prediction--${predictionTone(prediction)}`}>
      <span className="prediction__label">Model output</span>
      <span className="prediction__value">{prediction || "—"}</span>
    </span>
  );
}

export default function ResultSummary({ data, fileMeta, elapsedMs, previewUrl }) {
  if (!data) return null;

  if (data.status === "error") {
    return (
      <Alert tone="danger" title={`${data.error_type || "Analysis error"}: ${data.error || "Unknown error"}`}>
        <p>The analysis service rejected this request. No prediction or evidence was produced.</p>
      </Alert>
    );
  }

  if (data.status === "not_supported" || data.prediction == null) {
    return (
      <Alert tone="warning" title="Capability unavailable">
        <p>{data.explanation || "This capability is not implemented by the analysis service."}</p>
      </Alert>
    );
  }

  const forensics = data.forensics || {};
  const uncertainty = forensics.uncertainty || {};
  const metadata = forensics.input_metadata || {};
  const identity = forensics.model_identity || {};
  const regions = Array.isArray(forensics.suspicious_regions) ? forensics.suspicious_regions : [];
  const tone = predictionTone(data.prediction);

  return (
    <section className="result-summary" aria-labelledby="result-summary-title">
      <div className="result-summary__top">
        <div>
          <p className="eyebrow">Classification result</p>
          <h2 id="result-summary-title" className="result-summary__title">
            {data.prediction === "FAKE" ? "Manipulation signal detected" : data.prediction === "REAL" ? "No manipulation signal" : "Inconclusive"}
          </h2>
        </div>
        <PredictionBadge prediction={data.prediction} />
      </div>

      <div className="result-summary__grid">
        <div className="result-summary__score">
          <p className="score-head__label">Fake-class score</p>
          <div className="score-layout">
            <ScoreDial
              value={data.fake_probability}
              threshold={data.threshold}
              tone={tone === "danger" ? "danger" : tone === "success" ? "success" : "accent"}
            />
            <div className="score-meta">
              <p className="score-note">
                sigmoid(logit) · uncalibrated · not a validated authenticity probability
              </p>
              <div className="score-exact">
                <span>Exact</span>
                <code>{formatFixed(data.fake_probability, 6)}</code>
              </div>
              <div className="score-exact">
                <span>Threshold</span>
                <code>{formatFixed(data.threshold, 4)}</code>
              </div>
              <div className="score-exact">
                <span>Uncertainty</span>
                {uncertainty.outcome ? <StatusPill status={uncertainty.outcome} /> : <span>—</span>}
              </div>
            </div>
          </div>
        </div>

        <div className="result-summary__meta">
          <KeyValue
            columns={1}
            items={[
              { label: "Model", value: identity.display_name || data.model || "—" },
              { label: "Model ID", value: identity.model_id || "—", mono: true },
              { label: "Inference time", value: formatMs(data.inference_time_ms) },
              { label: "Round trip", value: formatMs(elapsedMs) },
            ]}
          />
        </div>
      </div>

      <div className="result-summary__facts">
        <KeyValue
          columns={4}
          items={[
            { label: "Source file", value: data.filename || fileMeta?.name || "—" },
            { label: "Dimensions", value: metadata.width && metadata.height ? `${metadata.width} × ${metadata.height}` : "—", mono: true },
            { label: "SHA-256", value: metadata.sha256 ? shortHash(metadata.sha256, 20) : "—", mono: true },
            { label: "Regions reviewed", value: regions.length ? `${regions.length} heuristic patches` : "None reported" },
          ]}
        />
      </div>

      {data.explanation ? (
        <p className="result-summary__explanation">{data.explanation}</p>
      ) : null}

      {previewUrl ? (
        <div className="result-summary__preview">
          <img src={previewUrl} alt={`Uploaded evidence: ${data.filename || "image"}`} />
          <p className="muted-note">
            <Icon name="info" size={14} /> Original upload. Region overlays and Grad-CAM are
            review aids, not validated localization.
          </p>
        </div>
      ) : null}
    </section>
  );
}
