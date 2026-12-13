import { Link } from "../components/Link";
import Icon from "../components/Icon";
import { PageHeader, SectionHeader, Alert, StatusPill, KeyValue, CopyButton } from "../components/ui";
import { SystemPanel, GovernancePanel, ClaimBoundaryPanel } from "../components/EvidencePanelContent";
import { useApp } from "../context/AppContext";
import { API_BASE_URL, MAX_UPLOAD_MB } from "../config";
import { basename, formatDateTime } from "../lib/format";
import { registryMeta, dfdcPreview } from "../data/datasetRegistry";

export function SystemEvidence() {
  return (
    <>
      <SystemPanel />
      <GovernancePanel />
      <ClaimBoundaryPanel />
    </>
  );
}

export default function SystemAccess() {
  const { health, refreshHealth } = useApp();
  const data = health.data;
  const online = health.state === "online" || health.state === "refreshing";

  return (
    <>
      <PageHeader
        eyebrow="System · Access"
        title="System and access"
        description="Runtime configuration, network posture and the security controls that are — and are not — implemented. No token or secret is displayed or stored by this interface."
        actions={
          <button type="button" className="btn btn--secondary" onClick={refreshHealth}>
            <Icon name="refresh" size={16} />
            Refresh status
          </button>
        }
      />

      <section className="auth-callout" aria-labelledby="auth-title">
        <div className="auth-callout__icon" aria-hidden="true">
          <Icon name="lock" size={24} />
        </div>
        <div>
          <p className="eyebrow">Authentication</p>
          <h2 id="auth-title">Authentication not enabled</h2>
          <p>
            IndicDeepGuard is a local research baseline. It does not implement user accounts,
            sessions or server-side authentication. No demo credentials are provided. Do not expose
            this service publicly.
          </p>
          <div className="auth-callout__pills">
            <StatusPill status="NOT IMPLEMENTED" />
            <StatusPill status="LOCAL ONLY" tone="warning" />
          </div>
        </div>
      </section>

      <div className="overview-grid overview-grid--two">
        <section className="panel" aria-labelledby="service-config">
          <SectionHeader
            id="service-config"
            eyebrow="Runtime"
            title="Analysis service"
            description="Reported by the live /health endpoint."
            actions={
              <StatusPill
                status={online ? "ONLINE" : health.state === "loading" ? "CHECKING" : "OFFLINE"}
                tone={online ? "success" : health.state === "loading" ? "muted" : "danger"}
              />
            }
          />
          <KeyValue
            columns={1}
            items={[
              { label: "Endpoint", value: API_BASE_URL, mono: true },
              { label: "Project", value: data?.project || "—" },
              { label: "Version", value: data?.version || "—", mono: true },
              { label: "Capability", value: data?.supported_capability || "—", mono: true },
              { label: "Checkpoint", value: data ? basename(data.checkpoint) : "—", mono: true },
              { label: "Checkpoint present", value: data ? (data.checkpoint_exists ? "Yes" : "No") : "—" },
              { label: "Device", value: data?.device || "—", mono: true },
              { label: "Last checked", value: health.checkedAt ? formatDateTime(health.checkedAt) : "—" },
            ]}
          />
          {health.error?.message ? (
            <Alert tone="warning" title="Last health check failed">
              <p>{health.error.message}</p>
            </Alert>
          ) : null}
          <div className="form-actions">
            <CopyButton value={API_BASE_URL} label="Copy endpoint" />
          </div>
        </section>

        <section className="panel" aria-labelledby="access-controls">
          <SectionHeader
            id="access-controls"
            eyebrow="Controls"
            title="What protects the service"
            description="The workstation relies on local binding and an operator gate, not on user authentication."
          />
          <KeyValue
            columns={1}
            items={[
              { label: "User authentication", value: <StatusPill status="NOT IMPLEMENTED" /> },
              { label: "Per-user authorization", value: <StatusPill status="NOT IMPLEMENTED" /> },
              { label: "Request audit log", value: <StatusPill status="NOT IMPLEMENTED" /> },
              { label: "Video endpoint gate", value: <StatusPill status="IMPLEMENTED" label="Enable flag + bearer token" /> },
              { label: "CORS origin allow-list", value: <StatusPill status="IMPLEMENTED" label="localhost:5173 only by default" /> },
              { label: "TLS", value: <StatusPill status="NOT IMPLEMENTED" label="Plain HTTP on loopback" /> },
            ]}
          />
          <p className="claim-note">
            Local binding and an allow-list are not authentication. Treat every exposed port as
            accessible to anyone who can reach it.
          </p>
        </section>
      </div>

      <section className="panel" aria-labelledby="video-gate">
        <SectionHeader
          id="video-gate"
          eyebrow="Operator gate"
          title="Experimental video endpoint"
          description="The video route is disabled unless the backend process is explicitly configured. The token is verified server-side; it is never a frontend environment variable."
        />
        <div className="gate-config">
          <div className="gate-config__row">
            <code>INDICDEEPGUARD_VIDEO_API_ENABLED</code>
            <span>Default <code>false</code>. Set to <code>true</code> to register the route.</span>
          </div>
          <div className="gate-config__row">
            <code>INDICDEEPGUARD_VIDEO_API_TOKEN</code>
            <span>A non-empty operator token. Missing or empty keeps the route closed.</span>
          </div>
          <div className="gate-config__row">
            <code>INDICDEEPGUARD_VIDEO_API_MAX_UPLOAD_BYTES</code>
            <span>Default 200,000,000 bytes. Enforced before decoding.</span>
          </div>
        </div>
        <Alert tone="warning" title="Do not place the token in the frontend">
          <p>
            The bearer token is typed per request in the video screen and sent only in the
            Authorization header. It is never written to localStorage, sessionStorage, a Vite
            environment variable or this report.
          </p>
        </Alert>
        <Link href="/investigate/video" className="btn btn--secondary btn--sm">
          Review video gating state
        </Link>
      </section>

      <div className="overview-grid overview-grid--two">
        <section className="panel" aria-labelledby="input-limits">
          <SectionHeader id="input-limits" eyebrow="Input surface" title="Accepted media" />
          <KeyValue
            columns={1}
            items={[
              { label: "Image formats", value: "JPG, JPEG, PNG, BMP, TIF, TIFF", mono: true },
              { label: "Image upload limit", value: `${MAX_UPLOAD_MB} MB (frontend mirror of server setting)` },
              { label: "Image pixels", value: "Max 8,000,000 pixels, 4096 × 4096 per side by default" },
              { label: "Video formats", value: "MP4, AVI, MOV, MKV, WebM", mono: true },
              { label: "Video duration", value: "Max 1,800 s by default" },
              { label: "Video frame size", value: "Min 64 × 64 per sampled frame" },
              { label: "Audio upload", value: <StatusPill status="NOT SUPPORTED" /> },
            ]}
          />
        </section>

        <section className="panel" aria-labelledby="storage-posture">
          <SectionHeader id="storage-posture" eyebrow="Storage" title="Where data goes" />
          <KeyValue
            columns={1}
            items={[
              { label: "Uploads", value: "Posted to the local backend over HTTP" },
              { label: "Artifacts", value: "Served from the local /artifacts static mount" },
              { label: "Evidence persistence", value: "None — browser memory per tab" },
              { label: "localStorage", value: "Appearance and sidebar preference only" },
              { label: "Third-party uploads", value: "None" },
              { label: "Model download", value: "None" },
            ]}
          />
          <p className="claim-note">
            The interface never requests a third-party hosted asset. Self-hosted fonts are served
            from this application.
          </p>
        </section>
      </div>

      <section className="panel" aria-labelledby="governance-link">
        <SectionHeader
          id="governance-link"
          eyebrow="Governance"
          title="Dataset and release state"
          description="Access posture does not imply research authorization. Both governance gates remain closed."
        />
        <KeyValue
          columns={2}
          items={[
            { label: "Registry version", value: registryMeta.version, mono: true },
            { label: "Registry inspection", value: <StatusPill status={registryMeta.inspection.status} /> },
            { label: "Research release", value: <StatusPill status="BLOCKED" /> },
            { label: "DFDC Preview", value: <StatusPill status="BLOCKED" /> },
          ]}
        />
        {dfdcPreview?.researchUse?.reason ? (
          <p className="muted-note">{dfdcPreview.researchUse.reason}</p>
        ) : null}
        <div className="form-actions">
          <Link href="/datasets" className="btn btn--ghost btn--sm">Dataset laboratory</Link>
          <Link href="/research" className="btn btn--ghost btn--sm">Research readiness</Link>
        </div>
      </section>
    </>
  );
}
