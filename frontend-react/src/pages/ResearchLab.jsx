import { Link } from "../components/Link";
import Icon from "../components/Icon";
import { PageHeader, SectionHeader, Alert, StatusPill, KeyValue, EmptyState } from "../components/ui";
import { SystemPanel, GovernancePanel, ClaimBoundaryPanel } from "../components/EvidencePanelContent";
import { useApp } from "../context/AppContext";
import { datasets, datasetStatusCounts, registryMeta } from "../data/datasetRegistry";
import { basename } from "../lib/format";

const CLAIM_STATUSES = [
  ["SOFTWARE_TEST_ONLY", "Only software fixtures are available; no research data claim is possible."],
  ["DATA_BLOCKED", "No authorized real dataset with governance evidence has been supplied."],
  ["ANNOTATION_BLOCKED", "Authoritative annotations and annotation governance are missing."],
  ["SPLIT_BLOCKED", "No leakage-safe identity or source-grouped split has been approved."],
  ["EXPERIMENTAL_UNTRAINED", "Architecture software exists but no trained checkpoint is recorded."],
  ["LOCAL_CHECKPOINT_UNVALIDATED", "A local checkpoint exists but independent evaluation is absent."],
  ["EVALUATION_BLOCKED", "No frozen evaluation protocol run on authorized data exists."],
  ["INDEPENDENT_VALIDATION_PENDING", "Independent validation evidence has not been recorded."],
  ["CALIBRATION_BLOCKED", "Calibration data and reliability validation are absent."],
  ["RESEARCH_READY", "All evidence prerequisites recorded. Not achieved here."],
];

const REPORT_SECTIONS = [
  ["Metrics", "Accuracy, F1, AUC and threshold analysis", "NOT_RUN"],
  ["Calibration", "Reliability diagram, ECE and confidence intervals", "NOT_RUN"],
  ["Temporal localization", "Frame and segment localization metrics", "NOT_RUN"],
  ["Cross-dataset generalization", "Held-out dataset transfer evaluation", "NOT_RUN"],
  ["Robustness", "Deterministic perturbation degradation study", "NOT_RUN"],
  ["Benchmark comparison", "Frozen EfficientNet/Xception comparison", "BLOCKED"],
];

const CLI_COMMANDS = [
  ["provenance-validate", "Validate experiment provenance against the specification"],
  ["checkpoint-audit", "Audit a checkpoint's identity, hash and declared readiness"],
  ["audit-chain-verify", "Verify the tamper-evident audit chain"],
  ["research-release-readiness", "Assess release readiness against the Phase 3L gates"],
];

export function ResearchLabEvidence() {
  return (
    <>
      <SystemPanel />
      <GovernancePanel />
      <ClaimBoundaryPanel />
    </>
  );
}

export default function ResearchLab() {
  const { health } = useApp();
  const data = health.data;
  const blockedDatasets = datasets.filter((dataset) => dataset.researchUse.allowed === false);
  const present = datasetStatusCounts.PRESENT || 0;

  return (
    <>
      <PageHeader
        eyebrow="Laboratory · Research readiness"
        title="Research laboratory"
        description="The evaluation gates are implemented. The evidence is not. This page shows the prerequisites, the recorded blocking state, and the deliberate absence of metrics."
        actions={<Link href="/datasets" className="btn btn--secondary">Dataset readiness</Link>}
      />

      <Alert tone="danger" title="Research release BLOCKED · no evaluation run exists">
        <p>
          No authorized real dataset, approved annotation set, leakage-safe split, trained research
          checkpoint or independent evaluation is recorded. Accuracy, F1, AUC, calibration and
          benchmark figures are therefore not displayed anywhere in this workstation.
        </p>
      </Alert>

      <div className="overview-grid">
        <section className="panel" aria-labelledby="claim-gates">
          <SectionHeader
            id="claim-gates"
            eyebrow="Phase 3K gate order"
            title="Research claim statuses"
            description="Statuses are ordered by precedence. The first unsatisfied prerequisite names the claim state."
          />
          <ol className="gate-list">
            {CLAIM_STATUSES.map(([status, description], index) => {
              const current = status === "DATA_BLOCKED";
              return (
                <li key={status} className={current ? "is-current" : ""}>
                  <span className="gate-list__index mono">{String(index + 1).padStart(2, "0")}</span>
                  <span className="gate-list__body">
                    <span className="gate-list__status">
                      <StatusPill status={status} tone={status === "RESEARCH_READY" ? "muted" : undefined} />
                      {current ? <span className="gate-list__marker">Documented position</span> : null}
                    </span>
                    <span className="gate-list__description">{description}</span>
                  </span>
                </li>
              );
            })}
          </ol>
          <p className="source-note">
            Source: core/evaluation/research_readiness.py and docs/PHASE_3K_RESEARCH_READINESS_GATES.md.
            The documented outcome after Phase 3J is DATA_BLOCKED.
          </p>
        </section>

        <section className="panel" aria-labelledby="release-gates">
          <SectionHeader
            id="release-gates"
            eyebrow="Phase 3L"
            title="Release readiness"
            description="Release is a separate gate from research readiness. Both remain closed."
          />
          <div className="release-gate">
            <span className="release-gate__icon" aria-hidden="true"><Icon name="lock" size={22} /></span>
            <div>
              <p className="release-gate__status">BLOCKED</p>
              <p>Provenance, checkpoint audit, audit-chain verification and readiness assessment are operator-run commands. No passing record is attached to this deployment.</p>
            </div>
          </div>
          <KeyValue
            columns={1}
            items={[
              { label: "Checkpoint in service", value: data ? basename(data.checkpoint) : "Unknown", mono: true },
              { label: "Checkpoint present", value: data ? (data.checkpoint_exists ? "Yes" : "No") : "Unknown" },
              { label: "Device", value: data?.device || "Unknown" },
              { label: "Research use approval", value: "None recorded" },
            ]}
          />
          <p className="claim-note claim-note--tight">
            The image baseline is a local checkpoint. It is not a trained, validated research model.
          </p>
        </section>
      </div>

      <section className="panel" aria-labelledby="evaluation-artifacts">
        <SectionHeader
          id="evaluation-artifacts"
          eyebrow="Evaluation"
          title="Report artifacts"
          description="The evaluation framework can produce these sections. No run has populated them in this checkout."
          actions={<StatusPill status="NOT RUN" />}
        />
        <div className="report-status-grid">
          {REPORT_SECTIONS.map(([title, description, status]) => (
            <article key={title} className="report-status">
              <div className="report-status__head">
                <h3>{title}</h3>
                <StatusPill status={status === "NOT_RUN" ? "NOT RUN" : status} />
              </div>
              <p>{description}</p>
            </article>
          ))}
        </div>
        <EmptyState icon="flask" title="No metrics are available to show">
          <p>
            Experiments/visual contains only a README. The interface will not render placeholder
            charts, synthetic curves or estimated figures. Run the gated evaluation pipeline on
            authorized data and integrate the resulting report before numbers can appear here.
          </p>
        </EmptyState>
      </section>

      <div className="overview-grid overview-grid--two">
        <section className="panel" aria-labelledby="dataset-gates">
          <SectionHeader id="dataset-gates" eyebrow="Data prerequisites" title="Registry gate state" />
          <KeyValue
            columns={1}
            items={[
              { label: "Registry version", value: registryMeta.version, mono: true },
              { label: "Datasets tracked", value: String(datasets.length) },
              { label: "Locally present", value: `${present} synthetic fixture set` },
              { label: "Research use disallowed", value: String(blockedDatasets.length) },
              { label: "Inspection status", value: <StatusPill status={registryMeta.inspection.status} /> },
            ]}
          />
          <p className="muted-note">{registryMeta.inspection.blocking_reason}</p>
          <Link href="/datasets" className="btn btn--ghost btn--sm">Inspect every dataset</Link>
        </section>

        <section className="panel" aria-labelledby="operator-commands">
          <SectionHeader
            id="operator-commands"
            eyebrow="Operator tooling"
            title="Operator audit commands"
            description="Run these inside the repository. The browser does not execute shell commands."
          />
          <ul className="command-list">
            {CLI_COMMANDS.map(([command, description]) => (
              <li key={command}>
                <code>{command}</code>
                <span>{description}</span>
              </li>
            ))}
          </ul>
          <p className="claim-note claim-note--tight">
            These commands audit existing evidence. A successful command does not train a model or
            authorize research data.
          </p>
        </section>
      </div>

      <section className="panel claim-panel" aria-labelledby="research-boundary">
        <SectionHeader id="research-boundary" eyebrow="Claim boundary" title="What this workstation will not do" />
        <div className="claim-grid">
          <div>
            <h3>No metric fabrication</h3>
            <p>No accuracy, F1, AUC, ECE or benchmark number is estimated, interpolated or seeded into the interface.</p>
          </div>
          <div>
            <h3>No readiness inflation</h3>
            <p>An adapter or a software gate does not make a dataset READY. UNKNOWN, MISSING and BLOCKED remain visible.</p>
          </div>
          <div>
            <h3>No premature release</h3>
            <p>Research and production release stay closed until the recorded evidence gates actually pass.</p>
          </div>
        </div>
      </section>
    </>
  );
}
