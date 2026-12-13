import { useMemo, useState } from "react";
import { Link } from "../components/Link";
import Icon from "../components/Icon";
import ResultSummary from "../components/ResultSummary";
import ForensicReport from "../components/ForensicReport";
import { AnalysisPanel, SystemPanel } from "../components/EvidencePanelContent";
import { PageHeader, SectionHeader, StatusPill, EmptyState, JsonTree, KeyValue, Alert } from "../components/ui";
import { useApp } from "../context/AppContext";
import { capabilities as snapshotCapabilities, CAPABILITY_SNAPSHOT_SCHEMA } from "../data/capabilities";
import { humanizeKey } from "../lib/format";

function normalizeCapabilities(source) {
  return Object.values(source || {}).map((entry) => ({
    id: entry.capability_id || entry.id,
    modality: entry.modality || "—",
    implementation: entry.implementation_status || entry.implementation,
    runtime: entry.runtime_status || entry.runtime,
    description: entry.description || "",
    boundary: entry.claim_boundary || entry.boundary || "",
  }));
}

function CapabilityTable({ items, caption }) {
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("ALL");

  const statuses = useMemo(
    () => ["ALL", ...Array.from(new Set(items.map((item) => item.implementation)))],
    [items],
  );

  const filtered = items.filter((item) => {
    const haystack = `${item.id} ${item.modality} ${item.description}`.toLowerCase();
    const matchesQuery = !query || haystack.includes(query.toLowerCase());
    const matchesStatus = status === "ALL" || item.implementation === status;
    return matchesQuery && matchesStatus;
  });

  return (
    <div className="capability-table">
      <div className="table-toolbar">
        <label className="search-field">
          <Icon name="search" size={15} />
          <span className="sr-only">Filter capabilities</span>
          <input
            type="search"
            placeholder="Filter by capability, modality or text"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
          />
        </label>
        <label className="select-field">
          <span className="sr-only">Filter by implementation status</span>
          <select value={status} onChange={(event) => setStatus(event.target.value)}>
            {statuses.map((option) => (
              <option key={option} value={option}>{option === "ALL" ? "All statuses" : option}</option>
            ))}
          </select>
        </label>
        <span className="table-toolbar__count">{filtered.length} of {items.length}</span>
      </div>
      <div className="table-wrap">
        <table className="data-table data-table--compact">
          <caption className="sr-only">{caption}</caption>
          <thead>
            <tr>
              <th scope="col">Capability</th>
              <th scope="col">Modality</th>
              <th scope="col">Implementation</th>
              <th scope="col">Runtime</th>
              <th scope="col">Claim boundary</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((item) => (
              <tr key={item.id}>
                <td>
                  <span className="mono capability-name">{item.id}</span>
                  <span className="capability-detail">{item.description}</span>
                </td>
                <td>{item.modality}</td>
                <td><StatusPill status={item.implementation} /></td>
                <td><StatusPill status={item.runtime} /></td>
                <td className="data-table__wrap muted-note">{item.boundary}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {!filtered.length ? <p className="muted-note table-empty">No capability matches the current filter.</p> : null}
      </div>
    </div>
  );
}

export function EvidenceExplorerEvidence() {
  return (
    <>
      <AnalysisPanel />
      <SystemPanel />
    </>
  );
}

export default function EvidenceExplorer() {
  const { analysis, clearPersistedView } = useApp();
  const [rawOpen, setRawOpen] = useState(false);

  const live = analysis?.result?.forensics?.component_availability;
  const liveCapabilities = normalizeCapabilities(live?.existing_capability_declarations?.capabilities);
  const liveCounts = live?.existing_capability_declarations?.status_counts;
  const execution = Object.values(live?.execution || {});
  const hasLive = liveCapabilities.length > 0;

  return (
    <>
      <PageHeader
        eyebrow="Investigations · Evidence"
        title="Evidence explorer"
        description="Inspect the exact evidence attached to the active analysis, including the backend's live capability declarations. Nothing on this page is inferred by the interface."
        actions={analysis ? <Link href="/reports" className="btn btn--secondary">Export report</Link> : null}
      />

      {analysis?.persistedId ? (
        <Alert tone="info" title={`Persisted investigation ${analysis.persistedId}`}>
          <p>
            Fetched from backend investigation history. Original media bytes are not stored, so
            preview-dependent views may be unavailable; the Grad-CAM artifact refers to backend
            artifact storage.{" "}
            <button type="button" className="btn btn--ghost btn--sm" onClick={clearPersistedView}>
              Clear persisted view
            </button>
          </p>
        </Alert>
      ) : null}

      {!analysis ? (
        <>
          <div className="panel">
            <EmptyState
              icon="fingerprint"
              title="No active analysis in this tab"
              action={<Link href="/investigate/image" className="btn btn--primary">Run an image analysis</Link>}
            >
              <p>
                Run a live analysis in this tab, or open a persisted investigation from
                Overview → Investigation history. Persisted records hold metadata and results
                only — never the original media bytes.
              </p>
            </EmptyState>
          </div>
          <section className="panel" aria-labelledby="snapshot-title">
            <SectionHeader
              id="snapshot-title"
              eyebrow="Reference snapshot"
              title="Capability declarations"
              description="Static mirror of the backend contract, shown because no live run is active. Run an analysis to replace this with the authoritative response."
              actions={<StatusPill status="REFERENCE SNAPSHOT" tone="neutral" />}
            />
            <p className="source-note">Schema: {CAPABILITY_SNAPSHOT_SCHEMA}</p>
            <CapabilityTable items={snapshotCapabilities} caption="Reference capability declarations" />
          </section>
        </>
      ) : (
        <>
          <ResultSummary
            data={analysis.result}
            fileMeta={analysis.file}
            elapsedMs={analysis.elapsedMs}
            previewUrl={analysis.previewUrl}
          />

          <section className="panel" aria-labelledby="live-declarations">
            <SectionHeader
              id="live-declarations"
              eyebrow="Live API response"
              title="Capability declarations"
              description="Returned by this analysis under existing_capability_declarations. These are the authoritative per-run states."
              actions={<StatusPill status="LIVE" tone="success" />}
            />
            {liveCounts ? (
              <div className="status-counts">
                {Object.entries(liveCounts).map(([label, count]) => (
                  <div key={label} className="status-count">
                    <span className="status-count__value">{count}</span>
                    <span className="status-count__label">{humanizeKey(label)}</span>
                  </div>
                ))}
              </div>
            ) : null}
            {hasLive ? (
              <CapabilityTable items={liveCapabilities} caption="Live capability declarations" />
            ) : (
              <p className="muted-note">This response did not include capability declarations.</p>
            )}
          </section>

          {execution.length ? (
            <section className="panel" aria-labelledby="live-execution">
              <SectionHeader
                id="live-execution"
                eyebrow="Execution"
                title="Component execution ledger"
                description="Runtime outcomes for every component in this run, including unavailable modules."
              />
              <div className="table-wrap">
                <table className="data-table data-table--compact">
                  <caption className="sr-only">Live component execution</caption>
                  <thead>
                    <tr>
                      <th scope="col">Component</th>
                      <th scope="col">Runtime</th>
                      <th scope="col">Implementation</th>
                      <th scope="col">Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {execution.map((entry) => (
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
            </section>
          ) : null}

          <section className="results" aria-labelledby="full-report">
            <SectionHeader
              id="full-report"
              eyebrow="Report"
              title="Full forensic report"
              description="Regions, artifacts, descriptors, uncertainty, provenance and limitations from this run."
            />
            <ForensicReport data={analysis.result} previewUrl={analysis.previewUrl} />
          </section>

          <section className="panel" aria-labelledby="raw-response">
            <SectionHeader
              id="raw-response"
              eyebrow="Audit"
              title="Raw response"
              description="The unmodified /analyze payload. Local absolute paths are absent from the schema except where the API reports them; do not publish this dump without review."
              actions={
                <button type="button" className="btn btn--ghost btn--sm" onClick={() => setRawOpen((current) => !current)}>
                  <Icon name={rawOpen ? "chevronDown" : "chevronRight"} size={14} />
                  {rawOpen ? "Collapse" : "Expand"}
                </button>
              }
            />
            <KeyValue
              columns={3}
              items={[
                { label: "Response status", value: analysis.result.status },
                { label: "Type", value: analysis.result.type },
                { label: "Schema", value: analysis.result.forensics?.schema || "—", mono: true },
              ]}
            />
            {rawOpen ? <JsonTree data={analysis.result} defaultOpen={1} /> : null}
          </section>
        </>
      )}
    </>
  );
}
