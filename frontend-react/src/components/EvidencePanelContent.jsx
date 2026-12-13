import { Link } from "./Link";
import Icon from "./Icon";
import { Meter, StatusPill, KeyValue } from "./ui";
import { useApp } from "../context/AppContext";
import { formatFixed, formatPercent, basename } from "../lib/format";
import { datasets, datasetStatusCounts, registryMeta } from "../data/datasetRegistry";

export function PanelSection({ title, children, hint }) {
  return (
    <section className="panel-section">
      {title ? <h3 className="panel-section__title">{title}</h3> : null}
      {hint ? <p className="panel-section__hint">{hint}</p> : null}
      {children}
    </section>
  );
}

export function AnalysisPanel() {
  const { analysis } = useApp();
  if (!analysis) {
    return (
      <PanelSection title="No active analysis">
        <p className="panel-copy">
          Run an image analysis to populate the evidence ledger. Results are held in this tab only
          and are never persisted to server-side storage.
        </p>
        <Link href="/investigate/image" className="btn btn--primary btn--sm btn--block">
          Start image analysis
          <Icon name="arrowRight" size={15} />
        </Link>
      </PanelSection>
    );
  }

  const { result, previewUrl, file } = analysis;
  const forensics = result.forensics || {};
  const uncertainty = forensics.uncertainty || {};
  const regions = Array.isArray(forensics.suspicious_regions) ? forensics.suspicious_regions : [];
  const tone = result.prediction === "FAKE" ? "danger" : result.prediction === "REAL" ? "success" : "accent";

  return (
    <>
      <PanelSection title="Active evidence">
        <div className="panel-evidence">
          {previewUrl ? (
            <img className="panel-evidence__thumb" src={previewUrl} alt={`Evidence preview: ${file?.name || "image"}`} />
          ) : null}
          <div className="panel-evidence__body">
            <span className={`panel-verdict panel-verdict--${tone}`}>{result.prediction || "—"}</span>
            <span className="panel-evidence__file" title={file?.name}>{file?.name || result.filename}</span>
          </div>
        </div>
        <div className="panel-score">
          <div className="panel-score__head">
            <span>Fake-class score</span>
            <span className="mono">{formatFixed(result.fake_probability, 6)}</span>
          </div>
          <Meter value={result.fake_probability} threshold={result.threshold} label="Fake-class score" tone={tone === "success" ? "success" : "accent"} />
          <div className="panel-score__foot">
            <span>threshold {formatFixed(result.threshold, 2)}</span>
            <span>{formatPercent(result.fake_probability)}</span>
          </div>
        </div>
        <p className="claim-note claim-note--tight">
          Uncalibrated sigmoid output. Not a validated authenticity probability.
        </p>
      </PanelSection>

      <PanelSection title="Evidence ledger">
        <KeyValue
          columns={1}
          items={[
            { label: "Regions reviewed", value: `${regions.length} heuristic patches` },
            { label: "Grad-CAM", value: <StatusPill status={forensics.gradcam?.status || "NOT RUN"} /> },
            { label: "Uncertainty", value: <StatusPill status={uncertainty.outcome || "NOT RUN"} /> },
            { label: "Calibrated", value: uncertainty.calibrated === false ? "No" : "—" },
          ]}
        />
        <div className="panel-actions">
          <Link href="/evidence" className="btn btn--secondary btn--sm">
            Open evidence explorer
          </Link>
          <Link href="/reports" className="btn btn--ghost btn--sm">
            Reports
          </Link>
        </div>
      </PanelSection>
    </>
  );
}

export function VideoPanel() {
  const { videoAnalysis } = useApp();
  if (!videoAnalysis) {
    return (
      <PanelSection title="Video endpoint gated">
        <p className="panel-copy">
          Experimental video forensics is disabled by default and requires an operator-configured
          bearer token. No verdict is produced for untrained models.
        </p>
        <Link href="/investigate/video" className="btn btn--secondary btn--sm btn--block">
          Review gating
        </Link>
      </PanelSection>
    );
  }
  const result = videoAnalysis.result;
  return (
    <PanelSection title="Video run">
      <div className="panel-evidence">
        {videoAnalysis.previewUrl ? (
          <video className="panel-evidence__thumb" src={videoAnalysis.previewUrl} muted playsInline aria-label="Uploaded video preview" />
        ) : null}
        <div className="panel-evidence__body">
          <StatusPill status={result.status} />
          <span className="panel-evidence__file">{result.filename}</span>
        </div>
      </div>
      <KeyValue
        columns={1}
        items={[
          { label: "Mode", value: result.analysis_mode, mono: true },
          { label: "Verdict available", value: result.verdict_available ? "Yes" : "No" },
          { label: "Clips", value: String(result.processing?.clip_count ?? "—") },
          { label: "Evidence items", value: String(result.evidence?.length ?? 0) },
        ]}
      />
    </PanelSection>
  );
}

export function SystemPanel() {
  const { health, refreshHealth } = useApp();
  const data = health.data;
  return (
    <PanelSection title="Service status">
      <div className={`service-state service-state--${health.state}`}>
        <span className="status-dot" aria-hidden="true" />
        <span>
          {health.state === "online" || health.state === "refreshing"
            ? "Backend reachable"
            : health.state === "loading"
              ? "Contacting backend"
              : "Backend unreachable"}
        </span>
      </div>
      {data ? (
        <KeyValue
          columns={1}
          items={[
            { label: "Project", value: data.project },
            { label: "Version", value: data.version, mono: true },
            { label: "Capability", value: data.supported_capability, mono: true },
            { label: "Checkpoint", value: basename(data.checkpoint), mono: true },
            { label: "Checkpoint exists", value: data.checkpoint_exists ? "Yes" : "No" },
            { label: "Device", value: data.device },
          ]}
        />
      ) : (
        <p className="panel-copy">
          {health.error?.message || "No response from the backend yet."}
        </p>
      )}
      <button type="button" className="btn btn--ghost btn--sm" onClick={refreshHealth}>
        <Icon name="refresh" size={14} /> Refresh status
      </button>
    </PanelSection>
  );
}

export function GovernancePanel() {
  const present = datasetStatusCounts.PRESENT || 0;
  return (
    <PanelSection title="Governance snapshot">
      <KeyValue
        columns={1}
        items={[
          { label: "Registry version", value: registryMeta.version, mono: true },
          { label: "Datasets tracked", value: String(datasets.length) },
          { label: "Locally present", value: `${present} (synthetic fixtures)` },
          { label: "Verified", value: registryMeta.verificationDate },
          { label: "DFDC Preview", value: <StatusPill status="BLOCKED" /> },
        ]}
      />
      <p className="claim-note claim-note--tight">
        An adapter existing does not make a dataset READY. No dataset download or licence
        acceptance is performed here.
      </p>
      <Link href="/datasets" className="btn btn--ghost btn--sm">
        Open dataset laboratory
      </Link>
    </PanelSection>
  );
}

export function ClaimBoundaryPanel() {
  return (
    <PanelSection title="Claim boundary">
      <ul className="panel-list">
        <li>No calibrated probability or confidence interval is produced.</li>
        <li>No research accuracy, F1, AUC or benchmark figure exists for this checkpoint.</li>
        <li>Audio detection and validated multimodal fusion are not implemented.</li>
        <li>Heuristic regions and Grad-CAM are review aids, not ground truth.</li>
      </ul>
    </PanelSection>
  );
}
