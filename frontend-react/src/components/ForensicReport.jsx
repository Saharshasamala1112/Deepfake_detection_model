import { useRef, useState } from "react";
import Icon from "./Icon";
import { SectionHeader, StatusPill, KeyValue, Alert, JsonTree } from "./ui";
import ExplainabilityViewer from "./ExplainabilityViewer";
import { formatFixed, humanizeKey, basename } from "../lib/format";

function RegionOverlay({ previewUrl, regions }) {
  const [show, setShow] = useState(true);
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const frameRef = useRef(null);
  const dragRef = useRef(null);

  if (!previewUrl || !regions.length) return null;

  const clampOffset = (next, nextScale) => {
    const frame = frameRef.current;
    if (!frame || nextScale <= 1) return { x: 0, y: 0 };
    const maxX = (frame.clientWidth * (nextScale - 1)) / 2;
    const maxY = (frame.clientHeight * (nextScale - 1)) / 2;
    return {
      x: Math.max(-maxX, Math.min(maxX, next.x)),
      y: Math.max(-maxY, Math.min(maxY, next.y)),
    };
  };

  const setZoom = (nextScale) => {
    const clamped = Math.min(4, Math.max(1, nextScale));
    setScale(clamped);
    setOffset((current) => clampOffset(current, clamped));
  };

  const onPointerDown = (event) => {
    if (scale <= 1) return;
    event.currentTarget.setPointerCapture?.(event.pointerId);
    dragRef.current = { startX: event.clientX - offset.x, startY: event.clientY - offset.y };
    setDragging(true);
  };

  const onPointerMove = (event) => {
    if (!dragging || !dragRef.current) return;
    setOffset(
      clampOffset(
        { x: event.clientX - dragRef.current.startX, y: event.clientY - dragRef.current.startY },
        scale,
      ),
    );
  };

  const endDrag = () => {
    dragRef.current = null;
    setDragging(false);
  };

  return (
    <div className="region-overlay">
      <div
        ref={frameRef}
        className={`region-overlay__frame zoom-stage ${scale > 1 ? "is-zoomed" : ""} ${dragging ? "is-dragging" : ""}`.trim()}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        <div
          className="zoom-inner"
          style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }}
        >
          <img src={previewUrl} alt="Uploaded image with heuristic region overlay" draggable={false} />
          {show ? (
            <svg
              className="region-overlay__svg"
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              aria-hidden="true"
            >
              {regions.map((entry) => {
                const box = entry.region || {};
                const normalized = Array.isArray(box.normalized) && box.normalized.length === 4
                  ? box.normalized
                  : null;
                if (!normalized) return null;
                const [x1, y1, x2, y2] = normalized;
                return (
                  <rect
                    key={entry.patch_id}
                    x={x1 * 100}
                    y={y1 * 100}
                    width={(x2 - x1) * 100}
                    height={(y2 - y1) * 100}
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth="0.5"
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}
            </svg>
          ) : null}
        </div>
        <span className="zoom-readout" aria-hidden="true">{Math.round(scale * 100)}%</span>
        <div className="zoom-toolbar" onPointerDown={(event) => event.stopPropagation()}>
          <button type="button" className="icon-btn" aria-label="Zoom out" disabled={scale <= 1} onClick={() => setZoom(scale - 0.5)}>
            <Icon name="minus" size={16} />
          </button>
          <button type="button" className="icon-btn" aria-label="Reset zoom" disabled={scale === 1} onClick={() => setZoom(1)}>
            <Icon name="refresh" size={16} />
          </button>
          <button type="button" className="icon-btn" aria-label="Zoom in" disabled={scale >= 4} onClick={() => setZoom(scale + 0.5)}>
            <Icon name="plus" size={16} />
          </button>
        </div>
      </div>
      <div className="region-overlay__footer">
        <p className="muted-note">
          <Icon name="info" size={14} /> Heuristic patch ranking over image descriptors — not a
          model-generated mask. Drag to pan when zoomed.
        </p>
        <button type="button" className="btn btn--ghost btn--sm" onClick={() => setShow((current) => !current)}>
          <Icon name={show ? "minus" : "plus"} size={14} />
          {show ? "Hide boxes" : "Show boxes"}
        </button>
      </div>
    </div>
  );
}

function RegionsTable({ regions }) {
  if (!regions.length) {
    return (
      <p className="muted-note">
        No suspicious regions were reported. This does not establish that an image is authentic.
      </p>
    );
  }
  return (
    <div className="table-wrap">
      <table className="data-table">
        <caption className="sr-only">Heuristic suspicious regions</caption>
        <thead>
          <tr>
            <th scope="col">Patch</th>
            <th scope="col">Region (x1, y1, x2, y2)</th>
            <th scope="col" className="num">Anomaly score</th>
            <th scope="col" className="num">Size</th>
          </tr>
        </thead>
        <tbody>
          {regions.map((entry) => {
            const box = entry.region || {};
            return (
              <tr key={entry.patch_id}>
                <td className="mono">{entry.patch_id}</td>
                <td className="mono">
                  {[box.x1, box.y1, box.x2, box.y2].every((value) => typeof value === "number")
                    ? `${box.x1}, ${box.y1}, ${box.x2}, ${box.y2}`
                    : "—"}
                </td>
                <td className="num mono">{formatFixed(entry.heuristic_anomaly_score, 6)}</td>
                <td className="num mono">{box.width && box.height ? `${box.width}×${box.height}` : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function scalarFromMap(map) {
  const entries = [];
  if (!map || typeof map !== "object") return entries;
  for (const [key, value] of Object.entries(map)) {
    if (Array.isArray(value) && value.length === 1 && typeof value[0] === "number") {
      entries.push([key, value[0]]);
    } else if (typeof value === "number") {
      entries.push([key, value]);
    }
  }
  return entries;
}

function DescriptorGroup({ title, map }) {
  const entries = scalarFromMap(map);
  if (!entries.length) return null;
  return (
    <div className="descriptor-group">
      <h4>{humanizeKey(title)}</h4>
      <dl className="descriptor-grid">
        {entries.map(([key, value]) => (
          <div key={key} className="descriptor-item">
            <dt>{humanizeKey(key)}</dt>
            <dd className="mono">{formatFixed(value, 6)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function ExecutionTable({ execution }) {
  const entries = Object.values(execution || {});
  if (!entries.length) {
    return <p className="muted-note">No component execution record was returned.</p>;
  }
  return (
    <div className="table-wrap">
      <table className="data-table data-table--compact">
        <caption className="sr-only">Forensic component execution</caption>
        <thead>
          <tr>
            <th scope="col">Component</th>
            <th scope="col">Runtime</th>
            <th scope="col">Implementation</th>
            <th scope="col">Reason</th>
          </tr>
        </thead>
        <tbody>
          {entries.map((entry) => (
            <tr key={entry.name}>
              <td className="mono">{entry.name}</td>
              <td><StatusPill status={entry.status} /></td>
              <td><StatusPill status={entry.implementation_status} /></td>
              <td className="data-table__wrap">{entry.reason}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function ForensicReport({ data, previewUrl }) {
  const forensics = data?.forensics;
  if (!forensics) {
    return (
      <Alert tone="info" title="No forensic report">
        <p>The analysis ran without the forensic evidence report. Re-run with forensic evidence enabled.</p>
      </Alert>
    );
  }

  const regions = Array.isArray(forensics.suspicious_regions) ? forensics.suspicious_regions : [];
  const uncertainty = forensics.uncertainty || null;
  const descriptors = forensics.descriptors || null;
  const gradcam = forensics.gradcam || null;
  const provenance = forensics.provenance || null;
  const limitations = Array.isArray(forensics.limitations) ? forensics.limitations : [];
  const processing = forensics.processing_config || null;
  const robustness = data.robustness_preview || null;
  const metadata = forensics.input_metadata || {};

  const frequency = descriptors?.frequency || null;
  const spatial = descriptors?.spatial || null;

  return (
    <div className="forensic-report">
      <section className="report-section" aria-labelledby="report-gradcam">
        <SectionHeader
          id="report-gradcam"
          eyebrow="Explainability"
          title="Visual evidence — Grad-CAM"
          description="What the model attended to for the FAKE-class logit. An attention aid, not proof of manipulation."
        />
        <ExplainabilityViewer
          gradcam={gradcam}
          previewUrl={previewUrl}
          modelLabel={forensics.model_identity?.display_name || data.model}
          modelId={forensics.model_identity?.model_id}
          checkpointName={forensics.model_identity?.checkpoint || basename(data.checkpoint)}
          explanationStatus={data.explanation_status}
        />
      </section>

      <section className="report-section" aria-labelledby="report-components">
        <SectionHeader
          id="report-components"
          eyebrow="Execution ledger"
          title="Forensic components"
          description="Every component declares its own implementation and runtime status. Unavailable components are shown, never silently omitted."
        />
        <ExecutionTable execution={forensics.component_availability?.execution} />
      </section>

      <section className="report-section" aria-labelledby="report-regions">
        <SectionHeader
          id="report-regions"
          eyebrow="Heuristic localization"
          title="Suspicious regions"
          description="Deterministic patch-grid ranking. These boxes are review leads, not ground-truth manipulation masks."
        />
        <RegionOverlay previewUrl={previewUrl} regions={regions} />
        <RegionsTable regions={regions} />
        {forensics.suspicious_region_claim_boundary ? (
          <p className="claim-note">{forensics.suspicious_region_claim_boundary}</p>
        ) : null}
      </section>

      <section className="report-section" aria-labelledby="report-uncertainty">
        <SectionHeader
          id="report-uncertainty"
          eyebrow="Review heuristic"
          title="Uncertainty assessment"
          description="A deterministic margin heuristic. Calibration is not implemented."
        />
        {uncertainty ? (
          <>
            <div className="uncertainty-banner">
              <div>
                <p className="eyebrow">Outcome</p>
                <p className="uncertainty-banner__outcome">
                  <StatusPill status={uncertainty.outcome} />
                </p>
              </div>
              <div className="uncertainty-banner__metrics">
                <div>
                  <span className="metric-label">Heuristic uncertainty</span>
                  <span className="metric-value mono">{formatFixed(uncertainty.heuristic_uncertainty, 6)}</span>
                </div>
                <div>
                  <span className="metric-label">Calibrated</span>
                  <span className="metric-value">{uncertainty.calibrated === false ? "No" : "—"}</span>
                </div>
                <div>
                  <span className="metric-label">Calibration status</span>
                  <span className="metric-value">{uncertainty.calibration_status || "—"}</span>
                </div>
              </div>
            </div>
            {Array.isArray(uncertainty.reasons) && uncertainty.reasons.length ? (
              <ul className="evidence-list">
                {uncertainty.reasons.map((reason) => (
                  <li key={reason}>{reason}</li>
                ))}
              </ul>
            ) : null}
          </>
        ) : (
          <p className="muted-note">Uncertainty review was not requested for this run.</p>
        )}
      </section>

      <section className="report-section" aria-labelledby="report-descriptors">
        <SectionHeader
          id="report-descriptors"
          eyebrow="Statistical summaries"
          title="Frequency and spatial descriptors"
          description="Whole-image descriptor summaries. They are not predictions, proof of manipulation or method attribution."
        />
        {descriptors ? (
          <details className="disclosure">
            <summary>Show descriptor values (research details)</summary>
          <div className="descriptor-columns">
            <div>
              <h3 className="subhead">Frequency domain</h3>
              {frequency?.maps ? (
                Object.entries(frequency.maps).map(([name, map]) => (
                  <DescriptorGroup key={name} title={name} map={map} />
                ))
              ) : (
                <p className="muted-note">No frequency maps were returned.</p>
              )}
            </div>
            <div>
              <h3 className="subhead">Spatial domain</h3>
              {spatial?.descriptors ? (
                Object.entries(spatial.descriptors).map(([name, map]) => (
                  <DescriptorGroup key={name} title={name} map={map} />
                ))
              ) : (
                <p className="muted-note">No spatial descriptors were returned.</p>
              )}
            </div>
          </div>
          </details>
        ) : (
          <p className="muted-note">Descriptors were not requested for this run.</p>
        )}
      </section>

      {robustness ? (
        <section className="report-section" aria-labelledby="report-robustness">
          <SectionHeader
            id="report-robustness"
            eyebrow="Exploratory probe"
            title="Robustness preview"
            description={robustness.claim_boundary || "Deterministic transform probe, not a robustness benchmark."}
          />
          <KeyValue
            columns={3}
            items={[
              { label: "Status", value: <StatusPill status={robustness.status} /> },
              { label: "Transform", value: robustness.transform?.name || robustness.transform || "—" },
              { label: "Seed", value: robustness.transform?.seed ?? "—", mono: true },
            ]}
          />
          <details className="disclosure">
            <summary>Transformed prediction comparison</summary>
            <JsonTree data={robustness} defaultOpen={1} />
          </details>
        </section>
      ) : null}

      <section className="report-section" aria-labelledby="report-provenance">
        <SectionHeader
          id="report-provenance"
          eyebrow="Audit trail"
          title="Provenance and claim boundaries"
          description="Where the result came from, and what it does not establish."
        />
        <div className="provenance-grid">
          <div className="panel panel--inset">
            <h3 className="subhead">Input</h3>
            <KeyValue
              columns={1}
              items={[
                { label: "Source reference", value: metadata.source_reference || "—", mono: true },
                { label: "SHA-256", value: metadata.sha256 || "—", mono: true },
                { label: "Color order", value: metadata.color_order || "—" },
                { label: "Coordinate space", value: metadata.coordinate_space || "—" },
                { label: "Preprocessing", value: processing?.classifier_preprocessing || "—" },
              ]}
            />
          </div>
          <div className="panel panel--inset">
            <h3 className="subhead">Sources</h3>
            <KeyValue
              columns={1}
              items={provenance
                ? Object.entries(provenance).map(([key, value]) => ({
                    label: humanizeKey(key),
                    value: String(value),
                  }))
                : [{ label: "Provenance", value: "Not reported" }]}
            />
          </div>
        </div>

        {limitations.length ? (
          <div className="limitations">
            <h3 className="subhead">Stated limitations</h3>
            <ul className="evidence-list">
              {limitations.map((limitation) => (
                <li key={limitation}>{limitation}</li>
              ))}
            </ul>
          </div>
        ) : null}

        {processing ? (
          <details className="disclosure">
            <summary>Processing configuration</summary>
            <JsonTree data={processing} defaultOpen={0} />
          </details>
        ) : null}
      </section>
    </div>
  );
}
