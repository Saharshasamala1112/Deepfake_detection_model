import { useEffect, useRef, useState } from "react";
import UploadBox from "../components/UploadBox";
import Icon from "../components/Icon";
import { Link } from "../components/Link";
import VideoReport from "../components/VideoReport";
import { VideoPanel, ClaimBoundaryPanel } from "../components/EvidencePanelContent";
import { PageHeader, SectionHeader, Alert, StatusPill, KeyValue, WorkflowSteps } from "../components/ui";
import { TemporalArt } from "../components/Illustrations";
import { useApp } from "../context/AppContext";
import { formatBytes, formatMs } from "../lib/format";

const VIDEO_MAX_BYTES = 200 * 1024 * 1024;
const API_BRIDGE = 64;

const DEFAULT_OPTIONS = {
  maxFrames: 32,
  samplingStrategy: "uniform",
  samplingStep: 1,
  startFrame: 0,
  clipLength: 8,
  stride: 8,
};

const ENDPOINT_STATES = {
  video_api_disabled: {
    title: "Video API disabled",
    detail:
      "The experimental video endpoint is switched off on this deployment. The interface will not bypass the operator gate. Start the backend with INDICDEEPGUARD_VIDEO_API_ENABLED=true and a configured token to enable it.",
  },
  video_api_token_not_configured: {
    title: "Operator token not configured",
    detail:
      "The backend has no video operator token configured. Set INDICDEEPGUARD_VIDEO_API_TOKEN on the server; never commit or store the token in this frontend.",
  },
  unauthorized: {
    title: "Access denied",
    detail:
      "The bearer token was missing or invalid. The token is verified by the backend with a constant-time comparison. Nothing was analyzed.",
  },
  busy: {
    title: "Video pipeline busy",
    detail:
      "Another video analysis is already running. The endpoint allows one video job at a time to protect the shared inference threadpool.",
  },
};

export function VideoInvestigationEvidence() {
  return (
    <>
      <VideoPanel />
      <ClaimBoundaryPanel />
    </>
  );
}

export default function VideoInvestigation() {
  const { videoAnalysis, runVideoAnalysis, clearVideoAnalysis } = useApp();
  const [file, setFile] = useState(null);
  const [token, setToken] = useState("");
  const [options, setOptions] = useState(DEFAULT_OPTIONS);
  const [pending, setPending] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState(null);
  const [endpointState, setEndpointState] = useState(null);
  const abortRef = useRef(null);

  useEffect(() => {
    if (!pending) return undefined;
    const started = performance.now();
    setElapsed(0);
    const interval = window.setInterval(() => setElapsed(performance.now() - started), 250);
    return () => window.clearInterval(interval);
  }, [pending]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const setOption = (name, value) => setOptions((current) => ({ ...current, [name]: value }));

  const validate = () => {
    const checks = [
      [options.maxFrames, 1, "Max frames"],
      [options.samplingStep, 1, "Sampling step"],
      [options.startFrame, 0, "Start frame"],
      [options.clipLength, 1, "Clip length"],
      [options.stride, 1, "Stride"],
    ];
    for (const [value, minimum, label] of checks) {
      if (!Number.isInteger(Number(value)) || Number(value) < minimum) {
        return `${label} must be an integer ≥ ${minimum}.`;
      }
    }
    if (Number(options.clipLength) > API_BRIDGE || Number(options.stride) > API_BRIDGE) {
      return `Clip length and stride must be ≤ ${API_BRIDGE} (server limit).`;
    }
    if (options.samplingStrategy === "every_n_frames" && Number(options.samplingStep) < 1) {
      return "Every-N-frames sampling requires a positive step.";
    }
    return null;
  };

  const run = async () => {
    if (!file || pending) return;
    const validationError = validate();
    if (validationError) {
      setError({ message: validationError, errorType: "invalid_options", status: 0 });
      return;
    }
    const controller = new AbortController();
    abortRef.current = controller;
    setPending(true);
    setError(null);
    setEndpointState(null);
    try {
      await runVideoAnalysis(
        file,
        token.trim() || null,
        {
          maxFrames: Number(options.maxFrames),
          samplingStrategy: options.samplingStrategy,
          samplingStep: Number(options.samplingStep),
          startFrame: Number(options.startFrame),
          clipLength: Number(options.clipLength),
          stride: Number(options.stride),
        },
        controller.signal,
      );
    } catch (caught) {
      if (caught?.name !== "AbortError") {
        const errorType = caught?.errorType || "error";
        if (ENDPOINT_STATES[errorType] || caught?.status === 404) {
          setEndpointState(
            ENDPOINT_STATES[errorType] || {
              title: "Video endpoint unavailable",
              detail:
                "The backend did not register a video analysis route. This deployment is running a build without the experimental video API.",
            },
          );
        }
        setError({ message: caught?.message || "Video analysis failed.", errorType, status: caught?.status || 0 });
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
    setToken("");
    setError(null);
    setEndpointState(null);
    clearVideoAnalysis();
  };

  return (
    <>
      <PageHeader
        eyebrow="Investigations · Video"
        title="Video analysis"
        description="Experimental frame scoring and temporal localization software. The endpoint is operator-gated, and this build never returns a FAKE/REAL verdict for untrained or unvalidated models."
        actions={<Link href="/system" className="btn btn--secondary">Gating configuration</Link>}
      />

      <Alert tone="warning" title="Experimental · gated · no verdict">
        <p>
          Video forensics requires a trained temporal model and authorized evaluation. Neither exists
          in this checkout. When enabled, the API returns uncalibrated frame and clip scores, model
          readiness records and evidence intervals — never a verdict.
        </p>
      </Alert>

      {endpointState ? (
        <section className="panel gate-panel" aria-labelledby="gate-title">
          <div className="gate-panel__icon" aria-hidden="true"><Icon name="lock" size={24} /></div>
          <div>
            <h2 id="gate-title">{endpointState.title}</h2>
            <p>{endpointState.detail}</p>
            <dl className="env-list">
              <div><dt>INDICDEEPGUARD_VIDEO_API_ENABLED</dt><dd>true</dd></div>
              <div><dt>INDICDEEPGUARD_VIDEO_API_TOKEN</dt><dd>&lt;operator secret&gt;</dd></div>
            </dl>
            <p className="claim-note claim-note--tight">
              Set these in the backend process environment. Do not place the token in a Vite
              environment variable, source file or browser storage.
            </p>
          </div>
        </section>
      ) : null}

      <WorkflowSteps
        steps={[
          {
            label: "Upload media",
            hint: file ? "Video selected" : "MP4, AVI, MOV, MKV or WebM",
            state: !file ? "current" : "done",
          },
          {
            label: "Select analysis",
            hint: "Sampling + operator token",
            state: videoAnalysis ? "done" : file ? "current" : "todo",
          },
          {
            label: "Examine results",
            hint: videoAnalysis ? "Timeline ready below" : "Frames, clips and evidence",
            state: videoAnalysis ? "current" : "todo",
          },
        ]}
      />

      <div className="investigation-grid">
        <section className="panel" aria-labelledby="video-form-title">
          <SectionHeader
            id="video-form-title"
            eyebrow="Input"
            title="Experimental video upload"
            description={`MP4, AVI, MOV, MKV or WebM. Server default limit 200 MB; the backend may enforce a lower limit.`}
          />

          <UploadBox
            kind="video"
            onSelect={setFile}
            disabled={pending}
            maxBytes={VIDEO_MAX_BYTES}
            title={file ? "Replace the selected video" : "Drop a video or browse"}
          />

          {file ? (
            <div className="selection selection--file">
              <div className="selection__info">
                <p className="selection__name">{file.name}</p>
                <p className="selection__meta">{formatBytes(file.size)} · {file.type || "unknown MIME"}</p>
              </div>
              <button type="button" className="btn btn--ghost btn--sm" onClick={() => setFile(null)} disabled={pending}>
                <Icon name="close" size={14} /> Remove
              </button>
            </div>
          ) : null}

          <div className="form-row">
            <label className="field">
              <span className="field__label">Operator bearer token</span>
              <input
                type="password"
                value={token}
                onChange={(event) => setToken(event.target.value)}
                placeholder="Required by the backend gate"
                autoComplete="off"
                spellCheck="false"
                disabled={pending}
              />
              <span className="field__hint">
                Sent only in the Authorization header for this request. Never stored, logged or read
                from localStorage.
              </span>
            </label>
          </div>

          <fieldset className="options" disabled={pending}>
            <legend>Sampling configuration</legend>
            <div className="options__grid options__grid--three">
              <label className="field">
                <span className="field__label">Max frames</span>
                <input type="number" min="1" max={API_BRIDGE} step="1" value={options.maxFrames} onChange={(event) => setOption("maxFrames", event.target.value)} />
              </label>
              <label className="field">
                <span className="field__label">Strategy</span>
                <select value={options.samplingStrategy} onChange={(event) => setOption("samplingStrategy", event.target.value)}>
                  <option value="uniform">uniform</option>
                  <option value="every_n_frames">every_n_frames</option>
                </select>
              </label>
              <label className="field">
                <span className="field__label">Step</span>
                <input type="number" min="1" step="1" value={options.samplingStep} onChange={(event) => setOption("samplingStep", event.target.value)} />
              </label>
              <label className="field">
                <span className="field__label">Start frame</span>
                <input type="number" min="0" step="1" value={options.startFrame} onChange={(event) => setOption("startFrame", event.target.value)} />
              </label>
              <label className="field">
                <span className="field__label">Clip length</span>
                <input type="number" min="1" max={API_BRIDGE} step="1" value={options.clipLength} onChange={(event) => setOption("clipLength", event.target.value)} />
              </label>
              <label className="field">
                <span className="field__label">Stride</span>
                <input type="number" min="1" max={API_BRIDGE} step="1" value={options.stride} onChange={(event) => setOption("stride", event.target.value)} />
              </label>
            </div>
          </fieldset>

          {error ? (
            <Alert tone="danger" title={`Video analysis failed${error.status ? ` · HTTP ${error.status}` : ""}`}>
              <p>{error.message}</p>
              <p className="mono muted-note">error_type: {error.errorType}</p>
            </Alert>
          ) : null}

          {pending ? (
            <div className="run-state" role="status" aria-live="polite">
              <span className="spinner" aria-hidden="true" />
              <div>
                <p className="run-state__title">Running experimental video pipeline…</p>
                <p className="run-state__detail">Decoding, sampling, scoring and assembling clip evidence · {formatMs(elapsed)}</p>
              </div>
              <button type="button" className="btn btn--ghost btn--sm" onClick={cancel}>Cancel</button>
            </div>
          ) : null}

          <div className="form-actions">
            <button type="button" className="btn btn--primary" onClick={run} disabled={!file || pending}>
              <Icon name="play" size={16} />
              {pending ? "Running…" : "Run experimental analysis"}
            </button>
            <button type="button" className="btn btn--secondary" onClick={reset} disabled={pending}>
              Clear session
            </button>
          </div>
        </section>

        <aside className="panel panel--aside" aria-labelledby="video-contract">
          <figure className="art-figure" style={{ marginBottom: 16 }}>
            <TemporalArt />
            <figcaption>Layered-frame illustration — sampled frames from a real run appear in results.</figcaption>
          </figure>
          <SectionHeader id="video-contract" eyebrow="Contract" title="What the endpoint returns" />
          <KeyValue
            columns={1}
            items={[
              { label: "Analysis mode", value: "experimental_video_forensics", mono: true },
              { label: "Verdict", value: <StatusPill status="UNAVAILABLE" label="Never produced" /> },
              { label: "Frame scores", value: "Uncalibrated sigmoid" },
              { label: "Temporal model", value: <StatusPill status="UNTRAINED" /> },
              { label: "Localization head", value: <StatusPill status="UNTRAINED" /> },
              { label: "Concurrency", value: "One video job" },
            ]}
          />
          <div className="side-note">
            <h3>Why it is gated</h3>
            <p>
              There is no authentication system in this checkout. A server-side enable flag plus
              bearer token is a stopgap control so experimental processing is not exposed by default.
            </p>
          </div>
          <div className="side-note">
            <h3>Audio track</h3>
            <p>
              Container audio may be recorded as metadata only. No audio detector exists, so it is
              never analyzed.
            </p>
          </div>
        </aside>
      </div>

      {videoAnalysis ? (
        <section className="results" aria-labelledby="latest-video-result">
          <SectionHeader
            id="latest-video-result"
            eyebrow="Session evidence"
            title="Latest video run"
            description="Rendered from the live experimental response. No verdict is inferred from scores."
          />
          <VideoReport payload={videoAnalysis.result} previewUrl={videoAnalysis.previewUrl} />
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
          <p className="eyebrow">No video run</p>
          <p>Configure sampling, provide an operator token and run the endpoint. The evidence panel will track the response.</p>
        </div>
      )}
    </>
  );
}
