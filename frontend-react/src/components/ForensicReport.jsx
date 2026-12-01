import { artifactUrl } from "../config";

const finite = (value) => typeof value === "number" && Number.isFinite(value);

const formatNumber = (value) => (finite(value) ? value.toFixed(6) : "—");
const formatScore = (value) => (finite(value) ? `${(value * 100).toFixed(1)}%` : "—");

function statusClass(status) {
  return `status-pill status-${String(status || "unknown").toLowerCase().replace(/_/g, "-")}`;
}

function ScalarSummary({ values, title }) {
  const entries = Object.entries(values || {}).filter(
    ([key, value]) =>
      !Array.isArray(value) &&
      (typeof value === "number" || typeof value === "string" || typeof value === "boolean") &&
      !key.endsWith("_shape"),
  );
  if (!entries.length) return null;
  return (
    <div className="descriptor-group">
      <h4>{title}</h4>
      <dl className="descriptor-grid">
        {entries.map(([key, value]) => (
          <div className="descriptor-item" key={key}>
            <dt>{key.replace(/_/g, " ")}</dt>
            <dd>{finite(value) ? formatNumber(value) : String(value)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function RegionOverlay({ regions, previewUrl, metadata }) {
  if (!previewUrl) {
    return (
      <p className="muted-note">
        Image preview is unavailable in this browser session; coordinates are listed below.
      </p>
    );
  }

  return (
    <div className="region-overlay-frame">
      <img src={previewUrl} alt="Original uploaded image with heuristic region overlays" />
      {regions.map((item, index) => {
        const box = item.region?.normalized;
        if (!Array.isArray(box) || box.length !== 4 || !box.every(finite)) return null;
        const [x1, y1, x2, y2] = box;
        return (
          <span
            key={item.patch_id || `region-${index}`}
            className="region-box"
            style={{
              left: `${x1 * 100}%`,
              top: `${y1 * 100}%`,
              width: `${(x2 - x1) * 100}%`,
              height: `${(y2 - y1) * 100}%`,
            }}
            title={`Patch ${item.patch_id || index}: heuristic score ${formatScore(item.heuristic_anomaly_score)}`}
          >
            <span className="region-box-label">{index + 1}</span>
          </span>
        );
      })}
      <p className="overlay-caption">
        Original pixel space · {metadata?.width || "—"} × {metadata?.height || "—"} ·
        boxes are heuristic review aids, not manipulation masks.
      </p>
    </div>
  );
}

function RobustnessPreview({ preview }) {
  if (!preview) return null;
  if (preview.status !== "SUCCESS") {
    return (
      <section className="forensic-section" aria-labelledby="robustness-heading">
        <h3 id="robustness-heading">Robustness preview</h3>
        <p className="muted-note">
          {preview.reason || "No transform preview was produced."} This is not a robustness metric.
        </p>
      </section>
    );
  }

  const comparison = preview.comparison;
  const lastTransform = preview.transforms?.[preview.transforms.length - 1] || {};
  return (
    <section className="forensic-section" aria-labelledby="robustness-heading">
      <h3 id="robustness-heading">Robustness preview</h3>
      <div className="robustness-preview-grid">
        {preview.preview_url && (
          <figure className="preview-figure">
            <img src={artifactUrl(preview.preview_url)} alt="Transformed preview image" />
            <figcaption>Transformed preview (source file unchanged)</figcaption>
          </figure>
        )}
        <div className="robustness-metadata">
          <dl className="descriptor-grid">
            <div className="descriptor-item">
              <dt>Transform</dt>
              <dd>{lastTransform.name || "—"}</dd>
            </div>
            <div className="descriptor-item">
              <dt>Seed</dt>
              <dd>{lastTransform.seed ?? "—"}</dd>
            </div>
            <div className="descriptor-item">
              <dt>Transform count</dt>
              <dd>{preview.transform_count ?? "—"}</dd>
            </div>
            <div className="descriptor-item">
              <dt>Before dimensions</dt>
              <dd>{(preview.before_shape || []).slice(-2).join(" × ") || "—"}</dd>
            </div>
            <div className="descriptor-item">
              <dt>After dimensions</dt>
              <dd>{(preview.after_shape || []).slice(-2).join(" × ") || "—"}</dd>
            </div>
            <div className="descriptor-item">
              <dt>Source immutable</dt>
              <dd>{preview.source_immutable ? "Yes" : "No"}</dd>
            </div>
          </dl>
          <details className="hash-details">
            <summary>Reproducibility hashes</summary>
            <p><strong>Before:</strong> <code>{preview.before_sha256 || "—"}</code></p>
            <p><strong>After:</strong> <code>{preview.after_sha256 || "—"}</code></p>
            <p><strong>Parameters:</strong> <code>{JSON.stringify(lastTransform.parameters || {})}</code></p>
          </details>
        </div>
      </div>
      {comparison && (
        <div className="exploratory-comparison">
          <h4>Exploratory prediction comparison</h4>
          <p>
            Original: <strong>{comparison.original?.prediction || "—"}</strong> ·
            transformed: <strong>{comparison.transformed?.prediction || comparison.transformed?.status || "—"}</strong>
          </p>
          <p>Threshold: {comparison.threshold ?? "—"}</p>
        </div>
      )}
      <p className="claim-boundary">{preview.claim_boundary}</p>
    </section>
  );
}

export default function ForensicReport({ result, previewUrl }) {
  const forensics = result.forensics;
  if (!forensics) {
    return (
      <section className="forensic-panel" aria-label="Forensic report">
        <p className="muted-note">Forensic evidence was not requested for this analysis.</p>
      </section>
    );
  }

  const components = Object.values(result.components || {});
  const regions = forensics.suspicious_regions || [];
  const metadata = forensics.input_metadata || {};
  const descriptors = forensics.descriptors;
  const uncertainty = forensics.uncertainty;

  const exportReport = () => {
    const safeName = String(result.filename || "analysis").replace(/[^A-Za-z0-9_.-]+/g, "_");
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${safeName}_forensic_report.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="forensic-panel" aria-labelledby="forensics-heading">
      <div className="forensic-panel-header">
        <div>
          <h2 id="forensics-heading">Forensic evidence review</h2>
          <p className="claim-boundary">{forensics.claim_boundary}</p>
        </div>
        <button type="button" className="export-btn" onClick={exportReport}>
          Export JSON
        </button>
      </div>

      <section className="forensic-section" aria-labelledby="components-heading">
        <h3 id="components-heading">Component availability</h3>
        <p className="muted-note">
          Runtime status describes this run. Implementation status describes the software capability.
        </p>
        <ul className="component-list">
          {components.map((component) => (
            <li className="component-item" key={component.name}>
              <div className="component-item-head">
                <strong>{component.name.replace(/_/g, " ")}</strong>
                <span className={statusClass(component.status)}>{component.status}</span>
              </div>
              <p>{component.reason || "No reason supplied."}</p>
              <small>Implementation: {component.implementation_status}</small>
            </li>
          ))}
        </ul>
      </section>

      <section className="forensic-section" aria-labelledby="regions-heading">
        <h3 id="regions-heading">Suspicious regions</h3>
        <p className="claim-boundary">
          Deterministic patch ranking for review only. These scores are not probabilities and
          these boxes are not model-generated localization masks.
        </p>
        {regions.length ? (
          <div className="region-layout">
            <RegionOverlay regions={regions} previewUrl={previewUrl} metadata={metadata} />
            <ol className="region-list">
              {regions.map((item, index) => {
                const region = item.region || {};
                return (
                  <li key={item.patch_id || `region-${index}`}>
                    <strong>#{index + 1} · {item.patch_id || "region"}</strong>
                    <span>heuristic score {formatScore(item.heuristic_anomaly_score)}</span>
                    <span>
                      x {region.x1 ?? "—"}–{region.x2 ?? "—"}, y {region.y1 ?? "—"}–{region.y2 ?? "—"}
                    </span>
                  </li>
                );
              })}
            </ol>
          </div>
        ) : (
          <p className="muted-note">No suspicious regions were reported for this run.</p>
        )}
      </section>

      {descriptors && (
        <section className="forensic-section" aria-labelledby="descriptors-heading">
          <h3 id="descriptors-heading">Frequency and spatial descriptors</h3>
          <p className="claim-boundary">
            Descriptive forensic features only; they are not predictions or proof of manipulation.
          </p>
          <div className="descriptor-columns">
            <ScalarSummary values={descriptors.frequency} title="Frequency summary" />
            <ScalarSummary values={descriptors.spatial} title="Spatial summary" />
          </div>
        </section>
      )}

      <section className="forensic-section" aria-labelledby="uncertainty-heading">
        <h3 id="uncertainty-heading">Uncertainty and review</h3>
        {uncertainty ? (
          <div className="uncertainty-summary">
            <span className={statusClass(uncertainty.outcome)}>{uncertainty.outcome}</span>
            <p>
              Heuristic margin: {formatScore(uncertainty.heuristic_uncertainty)} ·
              classifier confidence: {formatScore(uncertainty.classification_confidence)}
            </p>
            <ul>
              {(uncertainty.reasons || []).map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
            <p className="claim-boundary">
              Calibration status: {uncertainty.calibration_status || "NOT IMPLEMENTED"}.
              This is not a calibrated probability.
            </p>
          </div>
        ) : (
          <p className="muted-note">Uncertainty review was not requested.</p>
        )}
      </section>

      <section className="forensic-section" aria-labelledby="gradcam-heading">
        <h3 id="gradcam-heading">Grad-CAM state</h3>
        {forensics.gradcam?.status === "SUCCESS" ? (
          <>
            <p>Grad-CAM artifact generated by the existing inference pipeline.</p>
            <p className="claim-boundary">{forensics.gradcam.claim_boundary}</p>
          </>
        ) : (
          <p className="muted-note">
            {forensics.gradcam?.reason || "Grad-CAM was unavailable or not requested."}
          </p>
        )}
      </section>

      <RobustnessPreview preview={result.robustness_preview} />

      <section className="forensic-section" aria-labelledby="limitations-heading">
        <h3 id="limitations-heading">Limitations</h3>
        <ul className="limitation-list">
          {(result.limitations || []).map((limitation) => (
            <li key={limitation}>{limitation}</li>
          ))}
        </ul>
      </section>

      <details className="structured-report">
        <summary>Structured forensic report</summary>
        <pre>{JSON.stringify(forensics, null, 2)}</pre>
      </details>
    </section>
  );
}
