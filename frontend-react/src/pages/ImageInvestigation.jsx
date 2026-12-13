import { useEffect, useRef, useState } from "react";
import UploadBox from "../components/UploadBox";
import Icon from "../components/Icon";
import { Link } from "../components/Link";
import ResultSummary from "../components/ResultSummary";
import ForensicReport from "../components/ForensicReport";
import { AnalysisPanel, ClaimBoundaryPanel } from "../components/EvidencePanelContent";
import { PageHeader, SectionHeader, Alert, StatusPill, KeyValue, WorkflowSteps } from "../components/ui";
import { VisualForensicArt } from "../components/Illustrations";
import { useApp } from "../context/AppContext";
import { MAX_UPLOAD_MB } from "../config";
import { formatBytes, formatMs } from "../lib/format";

const ROBUSTNESS_TRANSFORMS = [
  "jpeg",
  "resize",
  "downscale",
  "upscale",
  "blur",
  "noise",
  "brightness",
  "contrast",
  "sharpen",
];

const DEFAULT_OPTIONS = {
  gradcam: true,
  forensics: true,
  includeRegions: true,
  includeDescriptors: true,
  includeUncertainty: true,
  includeLocalization: false,
  includeRobustness: false,
  robustnessTransform: "jpeg",
  robustnessValue: "",
  robustnessSeed: 0,
  compareTransformedPrediction: false,
  threshold: "",
};

function Toggle({ label, description, checked, onChange, disabled }) {
  return (
    <label className={`toggle ${disabled ? "is-disabled" : ""}`.trim()}>
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} disabled={disabled} />
      <span className="toggle__box" aria-hidden="true">
        <Icon name="check" size={12} />
      </span>
      <span className="toggle__text">
        <span className="toggle__label">{label}</span>
        {description ? <span className="toggle__description">{description}</span> : null}
      </span>
    </label>
  );
}

export function ImageInvestigationEvidence() {
  return (
    <>
      <AnalysisPanel />
      <ClaimBoundaryPanel />
    </>
  );
}

export default function ImageInvestigation() {
  const { analysis, runImageAnalysis, clearAnalysis, health } = useApp();
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [options, setOptions] = useState(DEFAULT_OPTIONS);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const abortRef = useRef(null);

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    if (!pending) return undefined;
    const started = performance.now();
    setElapsed(0);
    const interval = window.setInterval(() => setElapsed(performance.now() - started), 200);
    return () => window.clearInterval(interval);
  }, [pending]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const setOption = (name, value) => setOptions((current) => ({ ...current, [name]: value }));

  const validateOptions = () => {
    if (options.threshold !== "") {
      const parsed = Number(options.threshold);
      if (!Number.isFinite(parsed) || parsed < 0 || parsed > 1) {
        return "Decision threshold must be a number between 0 and 1.";
      }
    }
    if (!Number.isInteger(options.robustnessSeed) || options.robustnessSeed < 0 || options.robustnessSeed > 2 ** 32 - 1) {
      return "Robustness seed must be an integer between 0 and 2^32 − 1.";
    }
    if (options.includeRobustness && options.robustnessValue !== "") {
      const parsed = Number(options.robustnessValue);
      if (!Number.isFinite(parsed)) return "Robustness parameter must be a number or left blank.";
    }
    return null;
  };

  const analyze = async () => {
    if (!file || pending) return;
    const optionError = validateOptions();
    if (optionError) {
      setError({ message: optionError, errorType: "invalid_options", status: 0 });
      return;
    }
    const controller = new AbortController();
    abortRef.current = controller;
    setPending(true);
    setError(null);
    const queryOptions = {
      gradcam: options.gradcam,
      forensics: options.forensics,
      include_regions: options.includeRegions,
      include_descriptors: options.includeDescriptors,
      include_uncertainty: options.includeUncertainty,
      include_localization: options.includeLocalization,
      include_robustness: options.includeRobustness,
      robustness_transform: options.includeRobustness ? options.robustnessTransform : undefined,
      robustness_value: options.includeRobustness ? options.robustnessValue : undefined,
      robustness_seed: options.includeRobustness ? options.robustnessSeed : undefined,
      compare_transformed_prediction: options.includeRobustness && options.compareTransformedPrediction,
      threshold: options.threshold,
    };
    try {
      await runImageAnalysis(file, queryOptions, controller.signal);
    } catch (caught) {
      if (caught?.name !== "AbortError") {
        setError({
          message: caught?.message || "Analysis failed.",
          errorType: caught?.errorType || "error",
          status: caught?.status || 0,
        });
      }
    } finally {
      setPending(false);
      abortRef.current = null;
    }
  };

  const cancel = () => {
    abortRef.current?.abort();
    setPending(false);
  };

  const reset = () => {
    abortRef.current?.abort();
    setFile(null);
    setOptions(DEFAULT_OPTIONS);
    setError(null);
    clearAnalysis();
  };

  return (
    <>
      <PageHeader
        eyebrow="Investigations · Image"
        title="Image analysis"
        description="Run the existing EfficientNet-B0 baseline and assemble a forensic evidence report. Every module states its own status; unavailable localization and calibration remain visible."
        actions={
          analysis ? (
            <>
              <Link href="/evidence" className="btn btn--secondary">Evidence explorer</Link>
              <Link href="/reports" className="btn btn--ghost">Reports</Link>
            </>
          ) : null
        }
      />

      <Alert tone="info" title="Reading the result">
        <p>
          A higher raw logit means the FAKE class. The displayed score is sigmoid(logit): an
          uncalibrated model score, not a validated probability of authenticity. No research
          accuracy or benchmark claim is made for this checkpoint.
        </p>
      </Alert>

      <WorkflowSteps
        steps={[
          {
            label: "Upload media",
            hint: file ? "File selected" : "JPG, PNG, BMP or TIFF",
            state: !file ? "current" : "done",
          },
          {
            label: "Select analysis",
            hint: "Evidence modules below",
            state: analysis ? "done" : file ? "current" : "todo",
          },
          {
            label: "Examine results",
            hint: analysis ? "Result ready below" : "Score, regions and Grad-CAM",
            state: analysis ? "current" : "todo",
          },
        ]}
      />

      <div className="investigation-grid">
        <section className="panel" aria-labelledby="image-form-title">
          <SectionHeader
            id="image-form-title"
            eyebrow="Input"
            title="Evidence upload"
            description={`JPG, PNG, BMP or TIFF up to ${MAX_UPLOAD_MB} MB. Files are processed locally by the backend and are not sent to third parties.`}
          />

          <UploadBox
            kind="image"
            onSelect={setFile}
            disabled={pending}
            maxBytes={MAX_UPLOAD_MB * 1024 * 1024}
            title={file ? "Replace the selected image" : "Drop an image or browse"}
          />

          {file ? (
            <div className="selection">
              {previewUrl ? <img className="selection__preview" src={previewUrl} alt={`Selected file preview: ${file.name}`} /> : null}
              <div className="selection__info">
                <p className="selection__name">{file.name}</p>
                <p className="selection__meta">
                  {formatBytes(file.size)} · {file.type || "unknown MIME"}
                </p>
                <button type="button" className="btn btn--ghost btn--sm" onClick={() => setFile(null)} disabled={pending}>
                  <Icon name="close" size={14} /> Remove
                </button>
              </div>
            </div>
          ) : null}

          <fieldset className="options" disabled={pending}>
            <legend>Evidence modules</legend>
            <div className="options__grid">
              <Toggle
                label="Grad-CAM artifact"
                description="Model attention visualization. Not localization proof."
                checked={options.gradcam}
                onChange={(value) => setOption("gradcam", value)}
              />
              <Toggle
                label="Forensic evidence report"
                description="Component ledger, regions, descriptors, provenance."
                checked={options.forensics}
                onChange={(value) => setOption("forensics", value)}
              />
              <Toggle
                label="Heuristic suspicious regions"
                description="Deterministic patch-grid ranking over descriptors."
                checked={options.includeRegions}
                onChange={(value) => setOption("includeRegions", value)}
                disabled={!options.forensics}
              />
              <Toggle
                label="Frequency and spatial descriptors"
                description="Statistical summaries, not predictions."
                checked={options.includeDescriptors}
                onChange={(value) => setOption("includeDescriptors", value)}
                disabled={!options.forensics}
              />
              <Toggle
                label="Uncertainty review"
                description="Heuristic margin only. Calibration is not implemented."
                checked={options.includeUncertainty}
                onChange={(value) => setOption("includeUncertainty", value)}
                disabled={!options.forensics}
              />
              <Toggle
                label="Report localization availability"
                description="Records that model localization is unavailable. Generates no mask."
                checked={options.includeLocalization}
                onChange={(value) => setOption("includeLocalization", value)}
                disabled={!options.forensics}
              />
            </div>
          </fieldset>

          <div className="form-row">
            <label className="field">
              <span className="field__label">Decision threshold</span>
              <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={options.threshold}
                placeholder="0.5 (server default)"
                onChange={(event) => setOption("threshold", event.target.value)}
                disabled={pending}
              />
              <span className="field__hint">Applied to the sigmoid score. Empty uses the server default.</span>
            </label>
          </div>

          <fieldset className="options options--sub" disabled={pending || !options.forensics}>
            <legend>Exploratory robustness preview</legend>
            <Toggle
              label="Enable deterministic transform probe"
              description="A preprocessing probe, not a robustness metric."
              checked={options.includeRobustness}
              onChange={(value) => setOption("includeRobustness", value)}
              disabled={!options.forensics}
            />
            {options.includeRobustness && options.forensics ? (
              <div className="options__grid options__grid--three">
                <label className="field">
                  <span className="field__label">Transform</span>
                  <select value={options.robustnessTransform} onChange={(event) => setOption("robustnessTransform", event.target.value)}>
                    {ROBUSTNESS_TRANSFORMS.map((name) => (
                      <option key={name} value={name}>{name}</option>
                    ))}
                  </select>
                </label>
                <label className="field">
                  <span className="field__label">Parameter (optional)</span>
                  <input
                    type="number"
                    step="any"
                    value={options.robustnessValue}
                    placeholder="transform default"
                    onChange={(event) => setOption("robustnessValue", event.target.value)}
                  />
                </label>
                <label className="field">
                  <span className="field__label">Seed</span>
                  <input
                    type="number"
                    min="0"
                    step="1"
                    value={options.robustnessSeed}
                    onChange={(event) => setOption("robustnessSeed", Number(event.target.value))}
                  />
                </label>
                <Toggle
                  label="Compare transformed prediction"
                  checked={options.compareTransformedPrediction}
                  onChange={(value) => setOption("compareTransformedPrediction", value)}
                />
              </div>
            ) : null}
          </fieldset>

          {error ? (
            <Alert tone="danger" title={`Analysis failed${error.status ? ` · HTTP ${error.status}` : ""}`}>
              <p>{error.message}</p>
              {error.errorType && error.errorType !== "error" ? (
                <p className="mono muted-note">error_type: {error.errorType}</p>
              ) : null}
            </Alert>
          ) : null}

          {pending ? (
            <div className="run-state" role="status" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              <div>
                <p className="run-state__title">Analyzing image…</p>
                <p className="run-state__detail">
                  Classifying, extracting descriptors and assembling evidence · {formatMs(elapsed)}
                </p>
              </div>
              <button type="button" className="btn btn--ghost btn--sm" onClick={cancel}>Cancel</button>
            </div>
          ) : null}

          <div className="form-actions">
            <button type="button" className="btn btn--primary" onClick={analyze} disabled={!file || pending}>
              <Icon name="scan" size={16} />
              {pending ? "Analyzing…" : "Analyze image"}
            </button>
            <button type="button" className="btn btn--secondary" onClick={reset} disabled={pending && !file}>
              Clear session
            </button>
          </div>
        </section>

        <aside className="panel panel--aside" aria-labelledby="image-contract-title">
          <figure className="art-figure" style={{ marginBottom: 16 }}>
            <VisualForensicArt />
            <figcaption>Abstract mesh illustration — not detection output from your image.</figcaption>
          </figure>
          <SectionHeader id="image-contract-title" eyebrow="Contract" title="What this run returns" />
          <KeyValue
            columns={1}
            items={[
              { label: "Classifier", value: "EfficientNet-B0 · one logit" },
              { label: "Score", value: "sigmoid(logit) · uncalibrated" },
              { label: "Regions", value: "Heuristic patches · not a mask" },
              { label: "Grad-CAM", value: "Attention aid · not localization" },
              { label: "Localization", value: <StatusPill status="NOT IMPLEMENTED" /> },
              { label: "Calibration", value: <StatusPill status="NOT IMPLEMENTED" /> },
            ]}
          />
          <div className="side-note">
            <h3>Session handling</h3>
            <p>
              Results live in this browser tab only. The interface never writes operator tokens or
              evidence to localStorage. Only the appearance preference is stored.
            </p>
          </div>
          {health.data ? (
            <div className="side-note">
              <h3>Backend</h3>
              <p className="mono">{health.data.device} · {health.data.project} v{health.data.version}</p>
            </div>
          ) : null}
        </aside>
      </div>

      {analysis ? (
        <section className="results" aria-labelledby="latest-result">
          <SectionHeader
            id="latest-result"
            eyebrow="Session evidence"
            title="Latest image analysis"
            description="Rendered directly from the live /analyze response. Nothing below is synthesized."
            actions={
              <>
                <Link href="/evidence" className="btn btn--secondary btn--sm">Full evidence explorer</Link>
                <Link href="/reports" className="btn btn--ghost btn--sm">Export</Link>
              </>
            }
          />
          <ResultSummary
            data={analysis.result}
            fileMeta={analysis.file}
            elapsedMs={analysis.elapsedMs}
            previewUrl={analysis.previewUrl}
          />
          <ForensicReport data={analysis.result} previewUrl={analysis.previewUrl} />
        </section>
      ) : pending ? (
        <div className="skeleton" aria-hidden="true">
          <div className="skel-line skel-line--short" />
          <div className="skel-line skel-line--block" />
          <div className="skel-line" />
          <div className="skel-line skel-line--med" />
        </div>
      ) : (
        <div className="panel panel--empty">
          <p className="eyebrow">No session evidence</p>
          <p>Select an image and run the analysis to produce a report. The evidence panel will track the active result.</p>
        </div>
      )}
    </>
  );
}
