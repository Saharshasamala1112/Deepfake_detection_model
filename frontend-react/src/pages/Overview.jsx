import { useEffect, useState } from "react";
import { Link } from "../components/Link";
import Icon from "../components/Icon";
import { HeroSignature } from "../components/Illustrations";
import { SectionHeader, StatusPill, Alert, KeyValue } from "../components/ui";
import { SystemPanel, ClaimBoundaryPanel, GovernancePanel } from "../components/EvidencePanelContent";
import { useApp } from "../context/AppContext";
import { capabilities, CAPABILITY_SNAPSHOT_SCHEMA } from "../data/capabilities";
import { datasets, datasetStatusCounts, registryMeta, dfdcPreview } from "../data/datasetRegistry";
import { formatDateTime, basename, formatFixed } from "../lib/format";
import { listInvestigations, setInvestigationRetention } from "../lib/api";

const capabilityById = (id) => capabilities.find((entry) => entry.id === id);

const CAPABILITY_ICONS = {
  image_classification: "image",
  video_frame_scoring: "video",
  video_temporal_model: "activity",
  audio_spoof_detection: "wave",
  fusion_interface: "layers",
  forensic_evidence_report: "file",
};

function CapabilityRow({ id }) {
  const capability = capabilityById(id);
  if (!capability) return null;
  return (
    <div className="capability-row">
      <div className="capability-row__main">
        <span className="capability-row__icon" aria-hidden="true">
          <Icon name={CAPABILITY_ICONS[id] || "info"} size={16} />
        </span>
        <div className="capability-row__text">
          <h3>{capability.id.replace(/_/g, " ")}</h3>
          <p>{capability.description}</p>
        </div>
      </div>
      <div className="capability-row__status">
        <StatusPill status={capability.implementation} />
        <StatusPill status={capability.runtime} />
      </div>
    </div>
  );
}

function StatusLineItem({ label, value, detail, tone = "" }) {
  return (
    <div className="status-line__item">
      <p className="status-line__label">{label}</p>
      <p className={`status-line__value ${tone ? `status-line__value--${tone}` : ""}`.trim()}>{value}</p>
      {detail ? <p className="status-line__detail">{detail}</p> : null}
    </div>
  );
}

const EDITORIAL = [
  {
    index: "01",
    icon: "image",
    title: "Visual forensics",
    body: "The live EfficientNet-B0 image baseline, assembled with Grad-CAM, frequency and spatial descriptors and heuristic region ranking. The score is an uncalibrated sigmoid(logit) — never a validated authenticity probability.",
    meta: ["image_classification"],
    href: "/investigate/image",
    action: "Analyze an image",
  },
  {
    index: "02",
    icon: "video",
    title: "Temporal video analysis",
    body: "Operator-gated experimental frame scoring and clip evidence with sampled timestamps. The temporal model is untrained, so this workstation never returns a FAKE/REAL verdict for video.",
    meta: ["video_frame_scoring", "video_temporal_model"],
    href: "/investigate/video",
    action: "Open video analysis",
  },
  {
    index: "03",
    icon: "flask",
    title: "Research and reproducibility",
    body: "Dataset governance (registry 2.0), the Phase 3K readiness gates and the exact operator CLI audits. No authorized evaluation run exists, so no accuracy, F1 or calibration figures are displayed anywhere.",
    meta: ["visual_benchmark_protocol"],
    href: "/research",
    action: "Explore research",
  },
];

function InvestigationHistory() {
  const { openPersistedInvestigation } = useApp();
  const [records, setRecords] = useState([]);
  const [state, setState] = useState("loading");
  const [operatorToken, setOperatorToken] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [busyId, setBusyId] = useState(null);
  const [adminError, setAdminError] = useState(null);

  const load = () => {
    return listInvestigations(10)
      .then((payload) => {
        setRecords(Array.isArray(payload?.investigations) ? payload.investigations : []);
        setState("ready");
      })
      .catch(() => setState("unavailable"));
  };

  useEffect(() => {
    let cancelled = false;
    listInvestigations(10)
      .then((payload) => {
        if (cancelled) return;
        setRecords(Array.isArray(payload?.investigations) ? payload.investigations : []);
        setState("ready");
      })
      .catch(() => {
        if (!cancelled) setState("unavailable");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const retentionAction = async (record, action) => {
    setBusyId(record.id);
    setAdminError(null);
    try {
      const reason =
        action === "delete" ? "Deleted via investigation history (operator action)" : undefined;
      await setInvestigationRetention(record.id, action, reason, operatorToken.trim());
      if (action === "delete") setConfirmDeleteId(null);
      await load();
    } catch (caught) {
      setAdminError(caught?.message || "Retention action failed.");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section className="panel" aria-labelledby="investigation-history">
      <SectionHeader
        id="investigation-history"
        eyebrow="Persistence"
        title="Investigation history"
        description="Completed analyses recorded by this backend. Media bytes are not stored; only metadata, hashes and path-stripped results persist."
        actions={<Link href="/evidence" className="btn btn--ghost btn--sm">Evidence explorer</Link>}
      />
      <div className="form-row">
        <label className="field">
          <span className="field__label">Operator token (retention actions)</span>
          <input
            type="password"
            value={operatorToken}
            onChange={(event) => setOperatorToken(event.target.value)}
            placeholder="Backend INDICDEEPGUARD_ADMIN_TOKEN"
            autoComplete="off"
            spellCheck="false"
          />
          <span className="field__hint">
            Held in memory only for these requests. Without a configured backend admin token,
            archive/delete stay disabled server-side (fail-closed). Deleting a record deletes its
            stored metadata/result — original uploads were never stored.
          </span>
        </label>
      </div>
      {adminError ? (
        <Alert tone="danger" title="Retention action failed">
          <p>{adminError}</p>
        </Alert>
      ) : null}
      {state === "loading" ? (
        <p className="muted-note">Loading persisted investigations…</p>
      ) : state === "unavailable" ? (
        <p className="muted-note">
          History is unavailable on the currently running backend build. Restart the backend from
          the current checkout to enable persisted investigation records.
        </p>
      ) : records.length === 0 ? (
        <p className="muted-note">
          No persisted investigations yet. Run an image or video analysis and the record will
          appear here after a backend restart that includes the history routes.
        </p>
      ) : (
        <div>
          {records.map((record) => (
            <div className="history-row" key={record.id}>
              <span className="mono">{formatDateTime(record.created_at)}</span>
              <StatusPill status={record.kind === "video" ? "EXPERIMENTAL" : "SUCCESS"} label={record.kind} />
              <span className="history-row__file mono" title={record.filename || ""}>
                {record.filename || record.id}
                {typeof record.score === "number" ? (
                  <span className="muted-note"> · sigmoid {formatFixed(record.score, 4)}</span>
                ) : null}
              </span>
              <span className="history-row__actions">
                {record.prediction ? (
                  <StatusPill status={record.prediction} label={`Model output · ${record.prediction}`} />
                ) : (
                  <span className="muted-note">{record.status}</span>
                )}
                <button
                  type="button"
                  className="btn btn--ghost btn--sm"
                  onClick={async () => {
                    await openPersistedInvestigation(record.id);
                    window.location.hash = "#/evidence";
                  }}
                >
                  View
                </button>
                {record.retention_state === "ARCHIVED" ? (
                  <StatusPill status="ARCHIVED" tone="neutral" />
                ) : null}
                {record.retention_state === "ARCHIVED" ? (
                  <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    disabled={busyId === record.id}
                    onClick={() => retentionAction(record, "restore")}
                  >
                    Restore
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    disabled={busyId === record.id}
                    onClick={() => retentionAction(record, "archive")}
                  >
                    Archive
                  </button>
                )}
                {confirmDeleteId === record.id ? (
                  <>
                    <span className="muted-note">Delete this record?</span>
                    <button
                      type="button"
                      className="btn btn--danger btn--sm"
                      disabled={busyId === record.id}
                      onClick={() => retentionAction(record, "delete")}
                    >
                      Confirm delete
                    </button>
                    <button
                      type="button"
                      className="btn btn--ghost btn--sm"
                      onClick={() => setConfirmDeleteId(null)}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="btn btn--ghost btn--sm"
                    disabled={busyId === record.id}
                    onClick={() => setConfirmDeleteId(record.id)}
                  >
                    Delete
                  </button>
                )}
              </span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

export default function Overview() {
  const { health, analysis, videoAnalysis } = useApp();
  const data = health.data;
  const online = health.state === "online" || health.state === "refreshing";
  const present = datasetStatusCounts.PRESENT || 0;
  const blockedResearch = datasets.filter((dataset) => dataset.researchUse.allowed === false).length;

  const latestImage = analysis?.result && analysis.result.status !== "error" ? analysis : null;
  const latestVideo = videoAnalysis?.result ? videoAnalysis : null;
  const latest = latestVideo || latestImage;

  return (
    <>
      <section className="hero" aria-labelledby="hero-title">
        <div>
          <p className="eyebrow">IndicDeepGuard · Multimodal forensic intelligence</p>
          <h1 id="hero-title" className="hero__title">Truth requires evidence.</h1>
          <p className="hero__lead">
            Investigate digital media with multimodal forensic intelligence, transparent evidence
            and reproducible research.
          </p>
          <div className="hero__actions">
            <Link href="/investigate/image" className="btn btn--primary">
              <Icon name="scan" size={17} />
              Start an investigation
            </Link>
            <Link href="/research" className="btn btn--secondary">
              Explore research
            </Link>
          </div>
          <p className="hero__note">
            Local deployment · Media is processed by your backend only · No third-party uploads
          </p>
        </div>
        <div className="hero-art" aria-hidden="false">
          <HeroSignature />
        </div>
      </section>

      <section className="status-line" aria-label="Service status">
        <StatusLineItem
          label="Analysis service"
          value={online ? "Reachable" : health.state === "loading" ? "Checking" : "Offline"}
          detail={data ? `${data.project} · v${data.version}` : health.error?.message || "No /health response"}
          tone={online ? "success" : health.state === "loading" ? "" : "danger"}
        />
        <StatusLineItem
          label="Checkpoint"
          value={data ? basename(data.checkpoint) : "Unknown"}
          detail={data ? `${data.checkpoint_exists ? "Loaded on disk" : "Missing"} · ${data.device}` : "Requires /health"}
          tone={data?.checkpoint_exists ? "success" : "warning"}
        />
        <StatusLineItem
          label="Active capability"
          value="Image baseline"
          detail={data?.supported_capability || "image_deepfake_detection_baseline"}
          tone="accent"
        />
        <StatusLineItem
          label="Research release"
          value="Blocked"
          detail="No authorized dataset or validated evaluation"
          tone="danger"
        />
      </section>

      {latest ? (
        <section className="panel" aria-labelledby="latest-session">
          <SectionHeader
            id="latest-session"
            eyebrow="This session"
            title="Latest investigation"
            description={
              latest === latestVideo
                ? "Experimental video run — no verdict was produced. Full evidence is preserved in the Evidence explorer."
                : "Image result from this browser tab. Open the Evidence explorer for the complete record."
            }
            actions={
              <>
                <Link href="/evidence" className="btn btn--secondary btn--sm">Evidence explorer</Link>
                <Link href="/reports" className="btn btn--ghost btn--sm">Reports</Link>
              </>
            }
          />
          <KeyValue
            columns={3}
            items={[
              {
                label: "Source",
                value:
                  latest === latestVideo
                    ? latestVideo.file?.name || latestVideo.result?.filename || "Video upload"
                    : latestImage.result?.filename || latestImage.file?.name || "Image upload",
                mono: true,
              },
              {
                label: "Outcome",
                value:
                  latest === latestVideo
                    ? <StatusPill status={latestVideo.result?.status || "EXPERIMENTAL"} label="Experimental · no verdict" />
                    : <StatusPill status={latestImage.result?.prediction || "—"} label={`Model output · ${latestImage.result?.prediction || "—"}`} />,
              },
              {
                label: "Next step",
                value: "Review evidence, then export a client-side report if needed.",
              },
            ]}
          />
        </section>
      ) : null}

      <InvestigationHistory />

      <section aria-labelledby="capabilities-title">
        <SectionHeader
          id="capabilities-title"
          eyebrow="Capabilities"
          title="Three ways to investigate"
          description="What is implemented, what is gated, and what remains blocked — stated plainly."
        />
        <div className="editorial-list">
          {EDITORIAL.map((item) => (
            <article className="editorial-row" key={item.index}>
              <span className="editorial-row__index" aria-hidden="true">{item.index}</span>
              <span className="editorial-row__icon" aria-hidden="true">
                <Icon name={item.icon} size={19} />
              </span>
              <div>
                <h3>{item.title}</h3>
                <p>{item.body}</p>
                <div className="editorial-row__meta">
                  {item.meta.map((id) => {
                    const capability = capabilityById(id);
                    return capability ? (
                      <StatusPill key={id} status={capability.runtime} label={`${id.replace(/_/g, " ")} · ${capability.runtime}`} />
                    ) : null;
                  })}
                </div>
              </div>
              <Link href={item.href} className="btn btn--secondary btn--sm editorial-row__action">
                {item.action}
                <Icon name="arrowRight" size={15} />
              </Link>
            </article>
          ))}
        </div>
      </section>

      <div className="overview-grid overview-grid--two">
        <section className="panel panel--wide" aria-labelledby="capability-posture">
          <SectionHeader
            id="capability-posture"
            eyebrow="Capability posture"
            title="What is real, and what is not"
            description="Implementation and runtime states are reported separately. A software component can be implemented and still refuse to produce a verdict."
            actions={<StatusPill status="Phase 3L snapshot" tone="neutral" />}
          />
          <div className="capability-list">
            <CapabilityRow id="image_classification" />
            <CapabilityRow id="video_frame_scoring" />
            <CapabilityRow id="video_temporal_model" />
            <CapabilityRow id="audio_spoof_detection" />
            <CapabilityRow id="fusion_interface" />
            <CapabilityRow id="forensic_evidence_report" />
          </div>
          <p className="source-note">
            Source: {CAPABILITY_SNAPSHOT_SCHEMA}. Per-run declarations from the live API are shown
            in the <Link href="/evidence">Evidence explorer</Link>.
          </p>
        </section>

        <div className="stack">
          <section className="panel" aria-labelledby="dataset-posture">
            <SectionHeader id="dataset-posture" eyebrow="Dataset governance" title="Registry snapshot" />
            <KeyValue
              columns={1}
              items={[
                { label: "Registry version", value: registryMeta.version, mono: true },
                { label: "Datasets tracked", value: String(datasets.length) },
                { label: "Present locally", value: `${present} synthetic fixture set` },
                { label: "Research use disallowed", value: String(blockedResearch) },
                { label: "DFDC Preview", value: <StatusPill status="BLOCKED" /> },
                { label: "Last service check", value: health.checkedAt ? formatDateTime(health.checkedAt) : "—" },
              ]}
            />
            {dfdcPreview ? (
              <p className="claim-note claim-note--tight">{dfdcPreview.blocking_reason || dfdcPreview.researchUse.reason}</p>
            ) : null}
            <Link href="/datasets" className="btn btn--ghost btn--sm">Open registry</Link>
          </section>

          <section className="panel" aria-labelledby="evaluation-posture">
            <SectionHeader id="evaluation-posture" eyebrow="Research evidence" title="No evaluation run" />
            <Alert tone="warning" title="No Phase 3K/3L artifacts are present">
              <p>
                Accuracy, F1, AUC, calibration and benchmark figures are deliberately not displayed:
                no authorized real-data run exists to produce them.
              </p>
            </Alert>
            <Link href="/research" className="btn btn--ghost btn--sm">Review readiness gates</Link>
          </section>
        </div>
      </div>

      <section aria-labelledby="claim-panel-title">
        <SectionHeader
          id="claim-panel-title"
          eyebrow="Non-negotiable boundary"
          title="What this workstation does not claim"
        />
        <div className="claim-grid">
          <div>
            <h3>No calibrated certainty</h3>
            <p>The image score is sigmoid of a single logit. It is uncalibrated and must not be read as an authenticity probability.</p>
          </div>
          <div>
            <h3>No validated model</h3>
            <p>The checkpoint is a local baseline. No authorized real-data training, independent evaluation or benchmark exists.</p>
          </div>
          <div>
            <h3>No invented evidence</h3>
            <p>Regions, timestamps and heatmaps are rendered only when the backend returns them. Nothing is synthesized in the browser.</p>
          </div>
        </div>
      </section>
    </>
  );
}

export const OverviewEvidence = () => (
  <>
    <SystemPanel />
    <GovernancePanel />
    <ClaimBoundaryPanel />
  </>
);
