import { Link } from "../components/Link";
import Icon from "../components/Icon";
import { PageHeader, SectionHeader, Alert, StatusPill, KeyValue } from "../components/ui";
import { ClaimBoundaryPanel } from "../components/EvidencePanelContent";
import { AudioArt } from "../components/Illustrations";
import { capabilities } from "../data/capabilities";
import { datasets } from "../data/datasetRegistry";

const audioCapability = capabilities.find((entry) => entry.id === "audio_spoof_detection");
const consistencyCapability = capabilities.find((entry) => entry.id === "audio_video_consistency");
const audioDatasets = datasets.filter((dataset) => dataset.modality.includes("audio") || dataset.modality.includes("multimodal"));

export function AudioInvestigationEvidence() {
  return (
    <>
      <section className="panel-section">
        <h3 className="panel-section__title">Audio capability</h3>
        <div className="panel-evidence-state">
          <span className="status-dot status-dot--down" aria-hidden="true" />
          <span>No audio detector exists in this checkout</span>
        </div>
        <p className="panel-copy">
          The audio analysis screen intentionally accepts no input. There is no model to run, and no
          substitute is used.
        </p>
      </section>
      <ClaimBoundaryPanel />
    </>
  );
}

export default function AudioInvestigation() {
  return (
    <>
      <PageHeader
        eyebrow="Investigations · Audio"
        title="Audio analysis"
        description="This modality is not implemented. The workstation does not route audio through an image model, and it does not fabricate a score."
      />

      <section className="unavailable-hero" aria-labelledby="audio-unavailable">
        <div className="unavailable-hero__icon" aria-hidden="true">
          <Icon name="wave" size={30} />
        </div>
        <div>
          <p className="eyebrow">Capability status</p>
          <h2 id="audio-unavailable" className="unavailable-hero__code">
            NOT IMPLEMENTED — AUDIO DETECTION MODEL UNAVAILABLE
          </h2>
          <p className="unavailable-hero__body">
            No log-Mel, LFCC or CQCC front end, no audio embedding classifier and no spoof detector
            exists in this repository. Dataset access for ASVspoof, WaveFake and related resources is
            still blocked at the governance gate.
          </p>
          <div className="unavailable-hero__status">
            <StatusPill status={audioCapability.implementation} />
            <StatusPill status={audioCapability.runtime} />
          </div>
        </div>
      </section>

      <figure className="art-figure">
        <AudioArt />
        <figcaption>Sculptural waveform illustration — decorative only. No audio is analyzed in this workstation.</figcaption>
      </figure>

      <div className="overview-grid">
        <section className="panel" aria-labelledby="audio-missing">
          <SectionHeader
            id="audio-missing"
            eyebrow="Gap analysis"
            title="What is missing"
            description="Every item below is required before an audio result could be shown."
          />
          <ul className="evidence-list evidence-list--spaced">
            <li><strong>Feature front end.</strong> Log-Mel / LFCC / CQCC extraction with a frozen, declared configuration.</li>
            <li><strong>Spoof classifier.</strong> A trained model with an explicit identity, version and checkpoint hash.</li>
            <li><strong>Protocol labels.</strong> Authorized ASVspoof-style bona-fide / spoof labels and a leakage-safe split.</li>
            <li><strong>Calibration and evaluation.</strong> A frozen protocol, equal-error-rate analysis and independent validation.</li>
            <li><strong>Responsible approval.</strong> Recorded authorization for the data and the claim.</li>
          </ul>
        </section>

        <section className="panel" aria-labelledby="audio-boundary">
          <SectionHeader id="audio-boundary" eyebrow="Claim boundary" title="Why no substitute is used" />
          <Alert tone="danger" title="A spectrogram is not a classifier">
            <p>{audioCapability.boundary}</p>
            <p>{consistencyCapability.boundary}</p>
          </Alert>
          <p className="panel-copy">
            Running an image model on a spectrogram would produce a number with no validated meaning
            for audio spoofing. The interface therefore refuses the modality entirely.
          </p>
          <Link href="/multimodal" className="btn btn--ghost btn--sm">See the multimodal preview</Link>
        </section>
      </div>

      <section className="panel" aria-labelledby="audio-datasets">
        <SectionHeader
          id="audio-datasets"
          eyebrow="Dataset governance"
          title="Audio and multimodal datasets in the registry"
          description="These records describe access state only. None of them are locally present or approved for research use."
        />
        <div className="dataset-mini-grid">
          {audioDatasets.map((dataset) => (
            <article className="dataset-mini" key={dataset.id}>
              <div className="dataset-mini__head">
                <h3>{dataset.display_name}</h3>
                <StatusPill status={dataset.access.status} />
              </div>
              <KeyValue
                columns={1}
                items={[
                  { label: "Modality", value: dataset.modality.join(", ") },
                  { label: "Local availability", value: <StatusPill status={dataset.localAvailability.status} /> },
                  { label: "Research use", value: dataset.researchUse.allowed ? "Conditional" : "Disallowed" },
                ]}
              />
              <p className="muted-note">{dataset.researchUse.reason}</p>
            </article>
          ))}
        </div>
        <Link href="/datasets" className="btn btn--secondary btn--sm">Open full registry</Link>
      </section>

      <section className="panel panel--flush" aria-labelledby="audio-actions">
        <SectionHeader id="audio-actions" eyebrow="Allowed actions" title="What you can do instead" />
        <div className="action-list action-list--inline">
          <Link href="/investigate/image" className="action-card">
            <span className="action-card__icon"><Icon name="image" size={18} /></span>
            <span><strong>Analyze a still image</strong><small>Existing image baseline with forensic evidence</small></span>
            <Icon name="arrowRight" size={16} />
          </Link>
          <Link href="/investigate/video" className="action-card">
            <span className="action-card__icon"><Icon name="video" size={18} /></span>
            <span><strong>Run gated video forensics</strong><small>Frame and clip evidence; still no verdict</small></span>
            <Icon name="arrowRight" size={16} />
          </Link>
          <Link href="/research" className="action-card">
            <span className="action-card__icon"><Icon name="flask" size={18} /></span>
            <span><strong>Review readiness gates</strong><small>See exactly what blocks an audio model</small></span>
            <Icon name="arrowRight" size={16} />
          </Link>
        </div>
      </section>
    </>
  );
}
