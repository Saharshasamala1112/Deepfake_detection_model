import { Link } from "../components/Link";
import Icon from "../components/Icon";
import { PageHeader, SectionHeader, StatusPill, Alert, KeyValue, EmptyState } from "../components/ui";
import { AnalysisPanel, ClaimBoundaryPanel } from "../components/EvidencePanelContent";
import { useApp } from "../context/AppContext";
import { datasets, registryMeta } from "../data/datasetRegistry";
import {
  downloadDatasetReport,
  downloadImageReport,
  downloadVideoReport,
} from "../lib/report";
import { formatDateTime, formatMs } from "../lib/format";

export function ReportsEvidence() {
  return (
    <>
      <AnalysisPanel />
      <ClaimBoundaryPanel />
    </>
  );
}

const FORMAT_MATRIX = [
  {
    id: "image-json",
    label: "Image forensic report (JSON)",
    implementation: "IMPLEMENTED",
    detail:
      "Client-side serialization of the live /analyze response. Local filesystem paths are withheld.",
  },
  {
    id: "video-json",
    label: "Video experimental report (JSON)",
    implementation: "EXPERIMENTAL",
    detail:
      "Client-side serialization of the live /analyze/video response. No verdict is included or inferred.",
  },
  {
    id: "dataset-json",
    label: "Dataset governance export (JSON)",
    implementation: "IMPLEMENTED",
    detail: "Committed registry snapshot with policy, licence and access states.",
  },
  {
    id: "pdf",
    label: "Signed PDF case report",
    implementation: "NOT IMPLEMENTED",
    detail: "No PDF renderer, signing key or case file store exists in this checkout.",
  },
  {
    id: "chain",
    label: "Tamper-evident export chain",
    implementation: "NOT IMPLEMENTED",
    detail:
      "Operator-only CLI audit tooling exists, but the browser cannot append to an audit chain.",
  },
  {
    id: "share",
    label: "Shareable evidence link",
    implementation: "NOT IMPLEMENTED",
    detail:
      "No persistence, authentication or access control exists. Results stay in this browser tab.",
  },
];

function matrixTone(implementation) {
  if (implementation === "IMPLEMENTED") return "success";
  if (implementation === "EXPERIMENTAL") return "warning";
  return "muted";
}

export default function Reports() {
  const { analysis, videoAnalysis, health } = useApp();

  return (
    <>
      <PageHeader
        eyebrow="Output · Reports"
        title="Reports and exports"
        description="Exports are generated in the browser from live responses. There is no server-side report store, no signing key and no case-management system in this checkout."
        actions={
          analysis ? (
            <button
              type="button"
              className="btn btn--primary"
              onClick={() => downloadImageReport(analysis.result, analysis.file, health.data)}
            >
              <Icon name="download" size={16} />
              Export active image report
            </button>
          ) : null
        }
      />

      <Alert tone="warning" title="Experimental exports only">
        <p>
          These JSON files are faithful serializations of live API responses. They are not
          research evaluation reports, certificates or authenticity statements. The image and
          video scores are uncalibrated model outputs from a local baseline and experimental
          software respectively.
        </p>
      </Alert>

      <div className="overview-grid overview-grid--two">
        <section className="panel" aria-labelledby="active-image">
          <SectionHeader
            id="active-image"
            eyebrow="Session"
            title="Active image analysis"
            actions={
              analysis ? <StatusPill status="LIVE" /> : <StatusPill status="NOT RUN" />
            }
          />
          {analysis ? (
            <>
              <KeyValue
                columns={1}
                items={[
                  { label: "File", value: analysis.file?.name || analysis.result.filename },
                  { label: "Prediction", value: analysis.result.prediction || "—" },
                  { label: "Run time", value: formatMs(analysis.elapsedMs) },
                  { label: "Captured", value: formatDateTime(analysis.createdAt) },
                ]}
              />
              <div className="form-actions">
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => downloadImageReport(analysis.result, analysis.file, health.data)}
                >
                  <Icon name="download" size={15} /> Image JSON
                </button>
                <Link href="/evidence" className="btn btn--ghost btn--sm">
                  Review evidence
                </Link>
              </div>
            </>
          ) : (
            <EmptyState
              icon="file"
              title="No image report in this tab"
              action={
                <Link href="/investigate/image" className="btn btn--primary btn--sm">
                  Run an image analysis
                </Link>
              }
            >
              <p>Run the image path to produce a client-side export.</p>
            </EmptyState>
          )}
        </section>

        <section className="panel" aria-labelledby="active-video">
          <SectionHeader
            id="active-video"
            eyebrow="Session"
            title="Active video run"
            actions={
              videoAnalysis ? (
                <StatusPill status="EXPERIMENTAL" />
              ) : (
                <StatusPill status="NOT RUN" />
              )
            }
          />
          {videoAnalysis ? (
            <>
              <KeyValue
                columns={1}
                items={[
                  { label: "File", value: videoAnalysis.result.filename },
                  { label: "Status", value: <StatusPill status={videoAnalysis.result.status} /> },
                  { label: "Verdict available", value: videoAnalysis.result.verdict_available ? "Yes" : "No" },
                  { label: "Captured", value: formatDateTime(videoAnalysis.createdAt) },
                ]}
              />
              <div className="form-actions">
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => downloadVideoReport(videoAnalysis.result, videoAnalysis.file, health.data)}
                >
                  <Icon name="download" size={15} /> Video JSON
                </button>
                <Link href="/investigate/video" className="btn btn--ghost btn--sm">
                  Review run
                </Link>
              </div>
            </>
          ) : (
            <EmptyState
              icon="video"
              title="No video run in this tab"
              action={
                <Link href="/investigate/video" className="btn btn--secondary btn--sm">
                  Review video gating
                </Link>
              }
            >
              <p>The video endpoint is operator-gated and never produces a verdict.</p>
            </EmptyState>
          )}
        </section>
      </div>

      <section className="panel" aria-labelledby="format-matrix">
        <SectionHeader
          id="format-matrix"
          eyebrow="Capability"
          title="What can actually be exported"
          description="Only the formats marked implemented or experimental exist. Unimplemented formats are shown so the gap stays visible."
        />
        <div className="table-wrap">
          <table className="data-table data-table--compact">
            <caption className="sr-only">Export format implementation states</caption>
            <thead>
              <tr>
                <th scope="col">Format</th>
                <th scope="col">State</th>
                <th scope="col">Notes</th>
                <th scope="col">Action</th>
              </tr>
            </thead>
            <tbody>
              {FORMAT_MATRIX.map((row) => (
                <tr key={row.id}>
                  <td>{row.label}</td>
                  <td><StatusPill status={row.implementation} tone={matrixTone(row.implementation)} /></td>
                  <td className="data-table__wrap muted-note">{row.detail}</td>
                  <td>
                    {row.id === "image-json" ? (
                      <button
                        type="button"
                        className="btn btn--ghost btn--sm"
                        disabled={!analysis}
                        onClick={() => downloadImageReport(analysis.result, analysis.file, health.data)}
                      >
                        Export
                      </button>
                    ) : row.id === "video-json" ? (
                      <button
                        type="button"
                        className="btn btn--ghost btn--sm"
                        disabled={!videoAnalysis}
                        onClick={() => downloadVideoReport(videoAnalysis.result, videoAnalysis.file, health.data)}
                      >
                        Export
                      </button>
                    ) : row.id === "dataset-json" ? (
                      <button
                        type="button"
                        className="btn btn--ghost btn--sm"
                        onClick={() => downloadDatasetReport(registryMeta, datasets)}
                      >
                        Export
                      </button>
                    ) : (
                      <span className="muted-note">Unavailable</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="overview-grid overview-grid--two">
        <section className="panel" aria-labelledby="report-boundary">
          <SectionHeader id="report-boundary" eyebrow="Claim boundary" title="How to read an export" />
          <ul className="evidence-list evidence-list--spaced">
            <li>The image classifier emits one raw logit; the exported score is sigmoid(logit).</li>
            <li>No calibration, confidence interval or authenticity probability is exported.</li>
            <li>No accuracy, F1, AUC or benchmark figure exists for this checkpoint.</li>
            <li>Heuristic regions and Grad-CAM are review aids, not ground truth.</li>
            <li>Video output is experimental and contains no FAKE/REAL verdict.</li>
            <li>Local absolute paths are replaced before a file is written.</li>
          </ul>
        </section>

        <section className="panel" aria-labelledby="object-handling">
          <SectionHeader id="object-handling" eyebrow="Handling" title="Storage and retention" />
          <KeyValue
            columns={1}
            items={[
              { label: "Report store", value: <StatusPill status="NOT IMPLEMENTED" /> },
              { label: "Signing", value: <StatusPill status="NOT IMPLEMENTED" /> },
              { label: "Browser persistence", value: "None — in-memory only" },
              { label: "Upload destination", value: "Local backend only" },
              { label: "Third-party transfer", value: "None" },
            ]}
          />
          <p className="claim-note">
            Downloading a report writes a local file through the browser. The workstation does not
            track, revoke or expire exported files.
          </p>
          <Link href="/system" className="btn btn--ghost btn--sm">
            Review system and access posture
          </Link>
        </section>
      </div>
    </>
  );
}
