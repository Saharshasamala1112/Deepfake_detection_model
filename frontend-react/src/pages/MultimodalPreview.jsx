import { Link } from "../components/Link";
import Icon from "../components/Icon";
import { PageHeader, SectionHeader, Alert, StatusPill, KeyValue } from "../components/ui";
import { ClaimBoundaryPanel } from "../components/EvidencePanelContent";
import { MultimodalArt } from "../components/Illustrations";
import { capabilities } from "../data/capabilities";

const byId = (id) => capabilities.find((entry) => entry.id === id);

const stages = [
  {
    id: "image",
    label: "Image evidence",
    capability: byId("image_classification"),
    note: "One-logit EfficientNet-B0 plus descriptors, heuristic regions and Grad-CAM.",
  },
  {
    id: "video",
    label: "Video evidence",
    capability: byId("video_frame_scoring"),
    note: "Frame scoring exists; temporal localization software exists but its weights are untrained.",
  },
  {
    id: "audio",
    label: "Audio evidence",
    capability: byId("audio_spoof_detection"),
    note: "No detector. The stage cannot produce an input for fusion.",
  },
  {
    id: "fusion",
    label: "Fusion interface",
    capability: byId("fusion_interface"),
    note: "A software contract that routes declared results and refuses an unvalidated combination.",
  },
  {
    id: "validated",
    label: "Validated fusion model",
    capability: byId("validated_multimodal_fusion_model"),
    note: "No trained, calibrated or independently evaluated fusion model exists.",
  },
];

export function MultimodalEvidence() {
  const counts = capabilities.reduce((accumulator, capability) => {
    accumulator[capability.implementation] = (accumulator[capability.implementation] || 0) + 1;
    return accumulator;
  }, {});
  return (
    <>
      <section className="panel-section">
        <h3 className="panel-section__title">Preview only</h3>
        <div className="panel-evidence-state">
          <span className="status-dot status-dot--warn" aria-hidden="true" />
          <span>No fusion model is executed</span>
        </div>
        <p className="panel-copy">
          This page is an architectural preview. It produces no score, no ranking and no
          cross-modal claim.
        </p>
      </section>
      <section className="panel-section">
        <h3 className="panel-section__title">Snapshot counts</h3>
        <KeyValue
          columns={1}
          items={[
            { label: "Implemented & tested", value: String(counts["IMPLEMENTED AND TESTED"] || 0) },
            { label: "Partially implemented", value: String(counts["PARTIALLY IMPLEMENTED"] || 0) },
            { label: "Not implemented", value: String(counts["NOT IMPLEMENTED"] || 0) },
            { label: "Blocked", value: String(counts.BLOCKED || 0) },
          ]}
        />
      </section>
      <ClaimBoundaryPanel />
    </>
  );
}

export default function MultimodalPreview() {
  return (
    <>
      <PageHeader
        eyebrow="Investigations · Multimodal"
        title="Multimodal preview"
        description="An explicitly labelled architectural preview. It shows where a future fusion layer would sit and why this checkout cannot produce a fused result."
        actions={<StatusPill status="ARCHITECTURAL PREVIEW" tone="warning" />}
      />

      <Alert tone="warning" title="No multimodal inference is performed">
        <p>
          There is no trained fusion model. The fusion interface is a software contract that refuses
          unvalidated modality combinations. No fused score is calculated or displayed anywhere in
          this interface.
        </p>
      </Alert>

      <figure className="art-figure">
        <MultimodalArt />
        <figcaption>Convergence illustration — the fusion stage below is a contract, not a running model.</figcaption>
      </figure>

      <section className="panel pipeline-panel" aria-labelledby="pipeline-title">
        <SectionHeader
          id="pipeline-title"
          eyebrow="Architecture"
          title="Declared modality flow"
          description="Each stage carries its real implementation and runtime state. A blocked or unavailable stage stops the flow."
        />
        <ol className="pipeline">
          {stages.map((stage, index) => (
            <li className={`pipeline__stage pipeline__stage--${stage.capability.implementation === "NOT IMPLEMENTED" ? "off" : "on"}`} key={stage.id}>
              <div className="pipeline__index" aria-hidden="true">{String(index + 1).padStart(2, "0")}</div>
              <div className="pipeline__body">
                <div className="pipeline__head">
                  <h3>{stage.label}</h3>
                  <div className="pipeline__pills">
                    <StatusPill status={stage.capability.implementation} />
                    <StatusPill status={stage.capability.runtime} />
                  </div>
                </div>
                <p>{stage.note}</p>
                <p className="claim-note claim-note--tight">{stage.capability.boundary}</p>
              </div>
              <Icon name={stage.capability.implementation === "NOT IMPLEMENTED" ? "lock" : "arrowRight"} size={18} className="pipeline__arrow" />
            </li>
          ))}
        </ol>
        <div className="pipeline-stop">
          <Icon name="alert" size={18} />
          <p>
            Flow terminates at the fusion interface. A combination is refused unless every declared
            modality result is validated; audio is unavailable, so a complete validated combination
            cannot be formed.
          </p>
        </div>
      </section>

      <div className="overview-grid">
        <section className="panel" aria-labelledby="fusion-requirements">
          <SectionHeader id="fusion-requirements" eyebrow="Prerequisites" title="What validated fusion would require" />
          <ul className="evidence-list evidence-list--spaced">
            <li>Authorized real data for every modality, with provenance and consent recorded.</li>
            <li>Trained and independently evaluated detectors per modality.</li>
            <li>A frozen fusion protocol with calibrated per-modality confidence.</li>
            <li>A leakage-safe cross-modal split and an independent test set.</li>
            <li>Responsible approval of the exact multimodal claim.</li>
          </ul>
        </section>

        <section className="panel" aria-labelledby="fusion-boundaries">
          <SectionHeader id="fusion-boundaries" eyebrow="Boundaries" title="What this preview will never show" />
          <ul className="evidence-list evidence-list--spaced">
            <li>A fused probability, reliability weight or modality ranking.</li>
            <li>An audio-visual consistency score.</li>
            <li>A combined verdict inferred from separate model outputs.</li>
            <li>Synthetic demonstrations presented as measured results.</li>
          </ul>
          <p className="claim-note">{byId("fusion_interface").boundary}</p>
        </section>
      </div>

      <section className="panel panel--flush">
        <div className="action-list action-list--inline">
          <Link href="/investigate/image" className="action-card">
            <span className="action-card__icon"><Icon name="image" size={18} /></span>
            <span><strong>Run the available image path</strong><small>Real classifier output with evidence</small></span>
            <Icon name="arrowRight" size={16} />
          </Link>
          <Link href="/evidence" className="action-card">
            <span className="action-card__icon"><Icon name="fingerprint" size={18} /></span>
            <span><strong>Inspect live capability declarations</strong><small>Every component with its real status</small></span>
            <Icon name="arrowRight" size={16} />
          </Link>
          <Link href="/research" className="action-card">
            <span className="action-card__icon"><Icon name="flask" size={18} /></span>
            <span><strong>Read the readiness gates</strong><small>Why a validated fusion claim is blocked</small></span>
            <Icon name="arrowRight" size={16} />
          </Link>
        </div>
      </section>
    </>
  );
}
