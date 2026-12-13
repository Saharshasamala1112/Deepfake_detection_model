import { useEffect, useMemo, useState } from "react";
import Icon from "../components/Icon";
import { PageHeader, SectionHeader, StatusPill, KeyValue, Alert, CopyButton } from "../components/ui";
import { GovernancePanel, SystemPanel } from "../components/EvidencePanelContent";
import { datasets, registryMeta, datasetStatusCounts, dfdcPreview } from "../data/datasetRegistry";
import { downloadDatasetReport } from "../lib/report";
import { humanizeKey } from "../lib/format";
import { submitResearchContribution, listResearchContributions, reviewContribution, listAuditEvents, registerEvidenceRecord, listEvidenceRecords } from "../lib/api";

export function DatasetLabEvidence() {
  return (
    <>
      <GovernancePanel />
      <SystemPanel />
    </>
  );
}

const researchLabel = (dataset) => {
  if (dataset.researchUse.allowed === true) return "Conditional";
  if (dataset.researchUse.allowed === false) return "Disallowed";
  return "Unknown";
};

function DatasetDetail({ dataset }) {
  return (
    <div className="dataset-detail">
      <div className="dataset-detail__grid">
        <div>
          <h4>Licence</h4>
          <KeyValue
            columns={1}
            items={[
              { label: "Status", value: <StatusPill status={dataset.licence.status} /> },
              { label: "Summary", value: dataset.licence.summary || "—" },
              { label: "Accepted here", value: dataset.licence.accepted ? "Yes" : "No" },
              { label: "Source", value: dataset.licence.source_url || "—" },
            ]}
          />
        </div>
        <div>
          <h4>Access</h4>
          <KeyValue
            columns={1}
            items={[
              { label: "Status", value: <StatusPill status={dataset.access.status} /> },
              { label: "Credentials required", value: dataset.access.credentials_required ? "Yes" : "No" },
              { label: "Local paths", value: dataset.localPaths.length ? dataset.localPaths.join(", ") : "None", mono: true },
            ]}
          />
        </div>
        <div>
          <h4>Metadata and splits</h4>
          <KeyValue
            columns={1}
            items={[
              { label: "Required metadata", value: dataset.requiredMetadata.length ? dataset.requiredMetadata.join(", ") : "—" },
              { label: "Split roles", value: dataset.splitRoles.length ? dataset.splitRoles.join(", ") : "—" },
              { label: "Group policy", value: dataset.recommendedGroupPolicy || "—" },
            ]}
          />
        </div>
        <div>
          <h4>Research use</h4>
          <p className="dataset-detail__reason">{dataset.researchUse.reason}</p>
          {dataset.blocking_reason ? (
            <p className="claim-note">{dataset.blocking_reason}</p>
          ) : null}
        </div>
      </div>
      {dataset.officialSources.length ? (
        <div className="dataset-sources">
          <h4>Official sources</h4>
          <ul>
            {dataset.officialSources.map((source) => (
              <li key={source.url || source.title}>
                {source.url ? (
                  <a href={source.url} target="_blank" rel="noreferrer noopener">
                    {source.title || source.url}
                    <Icon name="external" size={13} />
                  </a>
                ) : (
                  source.title
                )}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

const PERMITTED_USES = ["research", "training", "evaluation", "redistribution", "derivative_dataset", "publication", "commercial"];

function EvidenceRegistryPanel() {
  const [token, setToken] = useState("");
  const [form, setForm] = useState({
    evidence_type: "LICENCE",
    issuer: "",
    title: "",
    source_ref: "",
    content_sha256: "",
    issued_at: "",
    expires_at: "",
    restrictions: "",
    dataset_id: "",
    local_path: "",
  });
  const [uses, setUses] = useState(["research", "training"]);
  const [records, setRecords] = useState([]);
  const [message, setMessage] = useState(null);
  const [pending, setPending] = useState(false);

  const load = () => {
    listEvidenceRecords(20)
      .then((payload) => setRecords(Array.isArray(payload?.evidence_records) ? payload.evidence_records : []))
      .catch(() => setRecords([]));
  };

  useEffect(() => {
    load();
  }, []);

  const set = (name, value) => setForm((current) => ({ ...current, [name]: value }));

  const submit = async (event) => {
    event.preventDefault();
    setPending(true);
    setMessage(null);
    try {
      const record = await registerEvidenceRecord(
        {
          ...form,
          source_ref: form.source_ref || undefined,
          issued_at: form.issued_at || undefined,
          expires_at: form.expires_at || undefined,
          restrictions: form.restrictions || undefined,
          dataset_id: form.dataset_id || undefined,
          local_path: form.local_path || undefined,
          permitted_uses: uses,
        },
        token.trim(),
      );
      setMessage({
        tone: "success",
        text: `Registered ${record.id} (${record.evidence_type}) — verification: ${record.verification_status}. Use this ID as the review evidence reference.`,
      });
      load();
    } catch (caught) {
      setMessage({ tone: "danger", text: caught?.message || "Evidence registration refused." });
    } finally {
      setPending(false);
    }
  };

  return (
    <section className="panel" aria-labelledby="evidence-registry">
      <SectionHeader
        id="evidence-registry"
        eyebrow="Evidence verification"
        title="Evidence records (fail-closed)"
        description="Approval requires references that resolve to records here: unexpired, hash-verified where a local file is bound, with explicit permitted uses. A non-empty string is not evidence."
      />
      <form onSubmit={submit}>
        <div className="form-row">
          <label className="field">
            <span className="field__label">Operator token</span>
            <input type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder="Backend INDICDEEPGUARD_ADMIN_TOKEN" autoComplete="off" spellCheck="false" />
          </label>
          <label className="field">
            <span className="field__label">Evidence type</span>
            <select value={form.evidence_type} onChange={(e) => set("evidence_type", e.target.value)}>
              <option value="LICENCE">Licence</option>
              <option value="PROVENANCE">Provenance</option>
              <option value="CONSENT">Consent</option>
              <option value="AUTHORIZATION">Authorization</option>
              <option value="ANNOTATION">Annotation</option>
              <option value="OTHER">Other</option>
            </select>
          </label>
        </div>
        <div className="form-row">
          <label className="field">
            <span className="field__label">Issuer / owner</span>
            <input value={form.issuer} onChange={(e) => set("issuer", e.target.value)} required placeholder="Who issued/owns this evidence?" />
          </label>
          <label className="field">
            <span className="field__label">Title</span>
            <input value={form.title} onChange={(e) => set("title", e.target.value)} required placeholder="Document title" />
          </label>
        </div>
        <div className="form-row">
          <label className="field">
            <span className="field__label">Content SHA-256</span>
            <input className="mono" value={form.content_sha256} onChange={(e) => set("content_sha256", e.target.value)} required placeholder="64 hex characters" />
          </label>
          <label className="field">
            <span className="field__label">Source reference</span>
            <input value={form.source_ref} onChange={(e) => set("source_ref", e.target.value)} placeholder="Acquisition/source descriptor" />
          </label>
        </div>
        <div className="form-row">
          <label className="field">
            <span className="field__label">Issued at (ISO, optional)</span>
            <input value={form.issued_at} onChange={(e) => set("issued_at", e.target.value)} placeholder="2026-01-01" />
          </label>
          <label className="field">
            <span className="field__label">Expires at (ISO, optional)</span>
            <input value={form.expires_at} onChange={(e) => set("expires_at", e.target.value)} placeholder="Leave blank only if no expiry is stated" />
          </label>
        </div>
        <div className="form-row">
          <label className="field">
            <span className="field__label">Dataset ID (optional)</span>
            <input value={form.dataset_id} onChange={(e) => set("dataset_id", e.target.value)} placeholder="Registry dataset id" />
          </label>
          <label className="field">
            <span className="field__label">Local evidence path (optional)</span>
            <input className="mono" value={form.local_path} onChange={(e) => set("local_path", e.target.value)} placeholder="Relative to controlled evidence dir; hash must match" />
          </label>
        </div>
        <fieldset className="options">
          <legend>Permitted uses (licence evidence)</legend>
          <div className="options__grid">
            {PERMITTED_USES.map((use) => (
              <label key={use} className="toggle">
                <input
                  type="checkbox"
                  checked={uses.includes(use)}
                  onChange={(e) =>
                    setUses((current) =>
                      e.target.checked ? [...current, use] : current.filter((item) => item !== use),
                    )
                  }
                />
                <span className="toggle__box" aria-hidden="true"><Icon name="check" size={12} /></span>
                <span className="toggle__text"><span className="toggle__label">{use}</span></span>
              </label>
            ))}
          </div>
        </fieldset>
        {message ? (
          <Alert tone={message.tone} title={message.tone === "success" ? "Evidence registered" : "Registration refused"}>
            <p>{message.text}</p>
          </Alert>
        ) : null}
        <div className="form-actions">
          <button type="submit" className="btn btn--primary" disabled={pending}>
            {pending ? "Registering…" : "Register evidence"}
          </button>
        </div>
      </form>
      <div className="side-note">
        <h3>Registered evidence</h3>
        {records.length === 0 ? (
          <p>No evidence records registered in this deployment.</p>
        ) : (
          records.map((record) => (
            <div key={record.id} className="history-row">
              <span className="mono">{record.id}</span>
              <StatusPill
                status={record.verification_status}
                tone={record.verification_status === "VERIFIED" ? "success" : record.verification_status === "EXPIRED" ? "danger" : "warning"}
              />
              <span className="history-row__file">
                <span className="mono">{record.evidence_type}</span> · {record.title} · {record.issuer}
                {(record.permitted_uses || []).length ? ` · uses: ${record.permitted_uses.join(", ")}` : ""}
                {record.expires_at ? ` · expires ${record.expires_at}` : ""}
              </span>
              <span className="mono muted-note">{record.content_sha256?.slice(0, 12)}…</span>
            </div>
          ))
        )}
      </div>
    </section>
  );
}

function ResearchContributionPanel() {
  const [form, setForm] = useState({
    filename: "",
    media_sha256: "",
    licence: "",
    consent_scope: "RESEARCH_CONTRIBUTION_ONLY",
    label_source: "",
    notes: "",
  });
  const [pending, setPending] = useState(false);
  const [message, setMessage] = useState(null);
  const [records, setRecords] = useState([]);
  const [historyState, setHistoryState] = useState("loading");
  const [adminToken, setAdminToken] = useState("");
  const [reviewTarget, setReviewTarget] = useState(null);
  const [reviewForm, setReviewForm] = useState({
    decision: "NEEDS_MORE_INFORMATION",
    reviewer: "",
    reason: "",
    provenance_ref: "",
    licence_evidence_ref: "",
  });
  const [reviewPending, setReviewPending] = useState(false);
  const [auditEvents, setAuditEvents] = useState([]);

  const loadAudit = () => {
    listAuditEvents(10)
      .then((payload) => setAuditEvents(Array.isArray(payload?.events) ? payload.events : []))
      .catch(() => setAuditEvents([]));
  };

  const load = () => {
    listResearchContributions(10)
      .then((payload) => {
        setRecords(Array.isArray(payload?.contributions) ? payload.contributions : []);
        setHistoryState("ready");
      })
      .catch(() => setHistoryState("unavailable"));
  };

  useEffect(() => {
    load();
    loadAudit();
  }, []);

  const submitReview = async (event) => {
    event.preventDefault();
    if (!reviewTarget) return;
    setReviewPending(true);
    setMessage(null);
    try {
      const updated = await reviewContribution(reviewTarget, reviewForm, adminToken.trim());
      setMessage({
        tone: "success",
        text: `Review recorded: ${updated.id} is now ${updated.status}. Training eligible: ${updated.training_eligible ? "yes" : "no"}. Approval alone never makes a dataset experiment-ready.`,
      });
      setReviewTarget(null);
      load();
      loadAudit();
    } catch (caught) {
      setMessage({
        tone: "danger",
        text: caught?.message || "The review action was refused by the backend.",
      });
    } finally {
      setReviewPending(false);
    }
  };

  const set = (name, value) => setForm((current) => ({ ...current, [name]: value }));

  const submit = async (event) => {
    event.preventDefault();
    if (!/^[0-9a-f]{64}$/i.test(form.media_sha256.trim())) {
      setMessage({ tone: "danger", text: "Media SHA-256 must be exactly 64 hexadecimal characters." });
      return;
    }
    setPending(true);
    setMessage(null);
    try {
      const record = await submitResearchContribution({
        ...form,
        media_sha256: form.media_sha256.trim().toLowerCase(),
      });
      setMessage({
        tone: "success",
        text: `Recorded ${record.id} as ${record.status}. Training eligible: no. Evaluation eligible: no. Promotion requires the dataset governance gates and recorded approval.`,
      });
      load();
    } catch (caught) {
      setMessage({
        tone: "danger",
        text: caught?.message || "The contribution could not be recorded on this backend build.",
      });
    } finally {
      setPending(false);
    }
  };

  return (
    <section className="panel" aria-labelledby="research-contribution">
      <SectionHeader
        id="research-contribution"
        eyebrow="Consent ledger"
        title="Research contribution (separate from inference)"
        description="Uploading media for analysis never authorizes research use. This ledger records metadata and consent only — no media bytes are uploaded here, and no record becomes training-eligible automatically."
      />
      <form onSubmit={submit}>
        <div className="form-row">
          <label className="field">
            <span className="field__label">Filename (reference only)</span>
            <input value={form.filename} onChange={(e) => set("filename", e.target.value)} required placeholder="e.g. clip_001.mp4" />
          </label>
          <label className="field">
            <span className="field__label">Media SHA-256</span>
            <input className="mono" value={form.media_sha256} onChange={(e) => set("media_sha256", e.target.value)} required placeholder="64 hex characters" />
          </label>
        </div>
        <div className="form-row">
          <label className="field">
            <span className="field__label">Licence / authorization</span>
            <input value={form.licence} onChange={(e) => set("licence", e.target.value)} required placeholder="e.g. dataset licence name + terms reference" />
          </label>
          <label className="field">
            <span className="field__label">Consent scope</span>
            <select value={form.consent_scope} onChange={(e) => set("consent_scope", e.target.value)}>
              <option value="RESEARCH_CONTRIBUTION_ONLY">Research contribution only (never inferred from analysis uploads)</option>
            </select>
          </label>
        </div>
        <div className="form-row">
          <label className="field">
            <span className="field__label">Authoritative label source</span>
            <input value={form.label_source} onChange={(e) => set("label_source", e.target.value)} required placeholder="Who defines the real/fake label, and where is it recorded?" />
            <span className="field__hint">Labels are never inferred by this workstation.</span>
          </label>
          <label className="field">
            <span className="field__label">Notes (optional)</span>
            <input value={form.notes} onChange={(e) => set("notes", e.target.value)} placeholder="Provenance notes" />
          </label>
        </div>
        {message ? (
          <Alert tone={message.tone} title={message.tone === "success" ? "Contribution recorded" : "Contribution not recorded"}>
            <p>{message.text}</p>
          </Alert>
        ) : null}
        <div className="form-actions">
          <button type="submit" className="btn btn--primary" disabled={pending}>
            <Icon name="lock" size={15} />
            {pending ? "Recording…" : "Record contribution for review"}
          </button>
        </div>
      </form>
      <div className="side-note">
        <h3>Recorded contributions</h3>
        {historyState === "loading" ? (
          <p>Loading consent ledger…</p>
        ) : historyState === "unavailable" ? (
          <p>The consent ledger is unavailable on the currently running backend build.</p>
        ) : records.length === 0 ? (
          <p>No research contributions have been recorded in this deployment.</p>
        ) : (
          records.map((record) => (
            <div key={record.id} className="history-row">
              <span className="mono">{record.id}</span>
              <StatusPill status={record.status} />
              <span className="history-row__file mono" title={record.filename}>
                {record.filename} · training eligible: {record.training_eligible ? "yes" : "no"}
                {record.reviewed_by ? ` · reviewed by ${record.reviewed_by}` : ""}
              </span>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                onClick={() => setReviewTarget(record.id === reviewTarget ? null : record.id)}
              >
                {record.id === reviewTarget ? "Close review" : "Review"}
              </button>
            </div>
          ))
        )}

        {reviewTarget ? (
          <form onSubmit={submitReview} className="side-note">
            <h3>Review {reviewTarget}</h3>
            <div className="form-row">
              <label className="field">
                <span className="field__label">Operator token</span>
                <input
                  type="password"
                  value={adminToken}
                  onChange={(e) => setAdminToken(e.target.value)}
                  placeholder="Backend INDICDEEPGUARD_ADMIN_TOKEN"
                  autoComplete="off"
                  spellCheck="false"
                />
                <span className="field__hint">Memory-only. Server enforces it; unset token = review disabled.</span>
              </label>
              <label className="field">
                <span className="field__label">Reviewer</span>
                <input value={reviewForm.reviewer} onChange={(e) => setReviewForm((c) => ({ ...c, reviewer: e.target.value }))} required placeholder="Reviewer identity/reference" />
              </label>
            </div>
            <div className="form-row">
              <label className="field">
                <span className="field__label">Decision</span>
                <select value={reviewForm.decision} onChange={(e) => setReviewForm((c) => ({ ...c, decision: e.target.value }))}>
                  <option value="NEEDS_MORE_INFORMATION">Needs more information</option>
                  <option value="APPROVED">Approved (requires evidence refs)</option>
                  <option value="REJECTED">Rejected (requires reason)</option>
                  <option value="SUSPENDED">Suspended (requires reason)</option>
                  <option value="WITHDRAWN">Withdrawn</option>
                </select>
              </label>
              <label className="field">
                <span className="field__label">Reason</span>
                <input value={reviewForm.reason} onChange={(e) => setReviewForm((c) => ({ ...c, reason: e.target.value }))} placeholder="Required for reject/suspend" />
              </label>
            </div>
            <div className="form-row">
              <label className="field">
                <span className="field__label">Provenance evidence ref</span>
                <input value={reviewForm.provenance_ref} onChange={(e) => setReviewForm((c) => ({ ...c, provenance_ref: e.target.value }))} placeholder="Registered EVD-… id required to approve" />
              </label>
              <label className="field">
                <span className="field__label">Licence evidence ref</span>
                <input value={reviewForm.licence_evidence_ref} onChange={(e) => setReviewForm((c) => ({ ...c, licence_evidence_ref: e.target.value }))} placeholder="Registered EVD-… id (research+training) to approve" />
              </label>
            </div>
            <div className="form-actions">
              <button type="submit" className="btn btn--primary" disabled={reviewPending}>
                {reviewPending ? "Recording review…" : "Record review decision"}
              </button>
            </div>
          </form>
        ) : null}

        <h3 style={{ marginTop: 18 }}>Audit history</h3>
        {auditEvents.length === 0 ? (
          <p>No governance audit events recorded yet.</p>
        ) : (
          auditEvents.map((event) => (
            <p key={event.id} className="mono">
              {event.created_at?.slice(0, 10)} · {event.action} · {event.entity_id}
              {event.from_state ? ` · ${event.from_state} → ${event.to_state}` : ` · ${event.to_state}`}
              {event.reason ? ` · ${event.reason}` : ""}
            </p>
          ))
        )}
      </div>
    </section>
  );
}

export default function DatasetLab() {
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("ALL");
  const [expanded, setExpanded] = useState(null);

  const accessStatuses = useMemo(
    () => ["ALL", ...Array.from(new Set(datasets.map((dataset) => dataset.access.status)))],
    [],
  );

  const filtered = datasets.filter((dataset) => {
    const haystack = `${dataset.id} ${dataset.display_name} ${dataset.modality.join(" ")} ${dataset.licence.summary}`.toLowerCase();
    const matchesQuery = !query || haystack.includes(query.toLowerCase());
    const matchesStatus = statusFilter === "ALL" || dataset.access.status === statusFilter;
    return matchesQuery && matchesStatus;
  });

  return (
    <>
      <PageHeader
        eyebrow="Laboratory · Data governance"
        title="Dataset laboratory"
        description="A read-only view of the committed registry. An adapter existing does not make a dataset READY; UNKNOWN, MISSING and BLOCKED states stay visible."
        actions={
          <button type="button" className="btn btn--secondary" onClick={() => downloadDatasetReport(registryMeta, datasets)}>
            <Icon name="download" size={16} />
            Export registry snapshot
          </button>
        }
      />

      <section className="status-strip status-strip--compact" aria-label="Registry summary">
        <div className="registry-stat">
          <span className="registry-stat__label">Registry version</span>
          <span className="registry-stat__value mono">{registryMeta.version}</span>
        </div>
        <div className="registry-stat">
          <span className="registry-stat__label">Datasets tracked</span>
          <span className="registry-stat__value">{datasets.length}</span>
        </div>
        <div className="registry-stat">
          <span className="registry-stat__label">Locally present</span>
          <span className="registry-stat__value">{datasetStatusCounts.PRESENT || 0}</span>
          <span className="registry-stat__detail">synthetic fixture set only</span>
        </div>
        <div className="registry-stat">
          <span className="registry-stat__label">Verification date</span>
          <span className="registry-stat__value mono">{registryMeta.verificationDate}</span>
        </div>
        <div className="registry-stat">
          <span className="registry-stat__label">Inspection</span>
          <StatusPill status={registryMeta.inspection.status} />
        </div>
      </section>

      {dfdcPreview ? (
        <section className="blocked-callout" aria-labelledby="dfdc-preview-blocked">
          <div className="blocked-callout__icon" aria-hidden="true"><Icon name="lock" size={22} /></div>
          <div>
            <h2 id="dfdc-preview-blocked">DFDC Preview remains BLOCKED</h2>
            <p>{dfdcPreview.blocking_reason || dfdcPreview.researchUse.reason}</p>
            <div className="blocked-callout__pills">
              <StatusPill status="BLOCKED" />
              <StatusPill status={dfdcPreview.access.status} />
              <StatusPill status={dfdcPreview.localAvailability.status} />
            </div>
          </div>
        </section>
      ) : null}

      <div className="overview-grid overview-grid--two">
        <section className="panel" aria-labelledby="registry-policy">
          <SectionHeader id="registry-policy" eyebrow="Policy" title="Acquisition boundary" />
          <KeyValue
            columns={2}
            items={[
              { label: "Downloads performed", value: registryMeta.policy.downloads_performed ? "Yes" : "No" },
              { label: "Licences accepted on user behalf", value: registryMeta.policy.licences_accepted_on_user_behalf ? "Yes" : "No" },
              { label: "Access requests submitted", value: registryMeta.policy.access_requests_submitted ? "Yes" : "No" },
              { label: "Private data uploaded", value: registryMeta.policy.private_data_uploaded ? "Yes" : "No" },
            ]}
          />
          <p className="muted-note">{registryMeta.policy.note}</p>
        </section>

        <section className="panel" aria-labelledby="status-vocabulary">
          <SectionHeader
            id="status-vocabulary"
            eyebrow="Vocabulary"
            title="Exact registry states"
            description="These five labels are the only implementation states. READY is not one of them."
          />
          <div className="vocabulary">
            {registryMeta.statusVocabulary.map((status) => (
              <StatusPill key={status} status={status} />
            ))}
          </div>
          <p className="muted-note">
            Inspection status: <StatusPill status={registryMeta.inspection.status} /> — {registryMeta.inspection.blocking_reason}
          </p>
        </section>
      </div>

      <section className="panel" aria-labelledby="dataset-registry">
        <SectionHeader
          id="dataset-registry"
          eyebrow="Registry"
          title="Tracked datasets"
          description="Search and filter the committed records. Expanding a row reveals licence, access, metadata, split and source details."
        />

        <div className="table-toolbar">
          <label className="search-field">
            <Icon name="search" size={15} />
            <span className="sr-only">Search datasets</span>
            <input
              type="search"
              placeholder="Search datasets, modality or licence"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
          <label className="select-field">
            <span className="sr-only">Filter by access status</span>
            <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
              {accessStatuses.map((status) => (
                <option key={status} value={status}>{status === "ALL" ? "All access states" : humanizeKey(status)}</option>
              ))}
            </select>
          </label>
          <span className="table-toolbar__count">{filtered.length} of {datasets.length}</span>
        </div>

        <div className="table-wrap">
          <table className="data-table dataset-table">
            <caption className="sr-only">Dataset registry records</caption>
            <thead>
              <tr>
                <th scope="col">Dataset</th>
                <th scope="col">Modality</th>
                <th scope="col">Access</th>
                <th scope="col">Local</th>
                <th scope="col">Research</th>
                <th scope="col">Licence</th>
                <th scope="col"><span className="sr-only">Details</span></th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((dataset) => {
                const open = expanded === dataset.id;
                return (
                  <FragmentRow
                    key={dataset.id}
                    dataset={dataset}
                    open={open}
                    onToggle={() => setExpanded(open ? null : dataset.id)}
                  />
                );
              })}
            </tbody>
          </table>
          {!filtered.length ? <p className="muted-note table-empty">No dataset matches the current filter.</p> : null}
        </div>
        <p className="source-note">
          Source: data_engineering/dataset_registry.json (schema {registryMeta.version}).{" "}
          <CopyButton value={registryMeta.verificationDate} label="Copy verification date" />
        </p>
      </section>

      <ResearchContributionPanel />

      <EvidenceRegistryPanel />

      <Alert tone="warning" title="Governance is not a formality">
        <p>
          Research use of any dataset requires the data owner's authorization, accepted terms,
          provenance and consent records, authoritative annotations and a leakage-safe split. This
          interface performs none of those actions and records no approval on your behalf.
        </p>
      </Alert>
    </>
  );
}

function FragmentRow({ dataset, open, onToggle }) {
  return (
    <>
      <tr className={open ? "is-open" : ""}>
        <td>
          <span className="dataset-name">{dataset.display_name}</span>
          <span className="dataset-id mono">{dataset.id}</span>
        </td>
        <td>{dataset.modality.join(", ")}</td>
        <td><StatusPill status={dataset.access.status} /></td>
        <td><StatusPill status={dataset.localAvailability.status} /></td>
        <td>
          <span className={`research-flag research-flag--${dataset.researchUse.allowed ? "conditional" : "blocked"}`}>
            {researchLabel(dataset)}
          </span>
        </td>
        <td><StatusPill status={dataset.licence.status} /></td>
        <td className="num">
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            aria-expanded={open}
            aria-controls={`dataset-detail-${dataset.id}`}
            onClick={onToggle}
          >
            <Icon name={open ? "chevronDown" : "chevronRight"} size={14} />
            {open ? "Close" : "Inspect"}
          </button>
        </td>
      </tr>
      {open ? (
        <tr id={`dataset-detail-${dataset.id}`} className="dataset-detail-row">
          <td colSpan={7}>
            <DatasetDetail dataset={dataset} />
          </td>
        </tr>
      ) : null}
    </>
  );
}
