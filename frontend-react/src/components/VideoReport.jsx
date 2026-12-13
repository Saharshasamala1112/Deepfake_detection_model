import { useRef, useState } from "react";
import Icon from "./Icon";
import { SectionHeader, StatusPill, KeyValue, Alert, JsonTree } from "./ui";
import { formatFixed, formatInt, basename } from "../lib/format";

function ScoreTrace({ frames }) {
  if (!frames.length) return null;
  const width = 560;
  const height = 120;
  const padding = 18;
  const scores = frames.map((frame) => Math.min(1, Math.max(0, frame.score)));
  const xs = frames.map((_, index) =>
    frames.length === 1 ? width / 2 : padding + (index / (frames.length - 1)) * (width - padding * 2),
  );
  const ys = scores.map((score) => height - padding - score * (height - padding * 2));
  const path = xs.map((x, index) => `${index === 0 ? "M" : "L"}${x.toFixed(1)},${ys[index].toFixed(1)}`).join(" ");
  return (
    <figure className="score-trace">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Uncalibrated frame scores across sampled timestamps">
        <line x1={padding} y1={height - padding - 0.5 * (height - padding * 2)} x2={width - padding} y2={height - padding - 0.5 * (height - padding * 2)} className="score-trace__threshold" />
        <line x1={padding} y1={height - padding} x2={width - padding} y2={height - padding} className="score-trace__axis" />
        <path d={path} className="score-trace__line" />
        {xs.map((x, index) => (
          <circle key={index} cx={x} cy={ys[index]} r="2.6" className="score-trace__dot" />
        ))}
      </svg>
      <figcaption>
        Uncalibrated sigmoid frame scores. The dashed line marks the score threshold; it is not a
        validated decision boundary.
      </figcaption>
    </figure>
  );
}

function TimelineStrip({ clips, duration, onSeek }) {
  const segments = clips.flatMap((entry) =>
    (entry.localization?.segments || []).filter(
      (segment) =>
        typeof segment.start_timestamp_seconds === "number" &&
        typeof segment.end_timestamp_seconds === "number",
    ),
  );
  const frameTimes = clips.flatMap((entry) =>
    (entry.localization?.timestamps_seconds || []).filter((value) => typeof value === "number"),
  );
  if (!(duration > 0) || (!segments.length && !frameTimes.length)) return null;
  const pct = (value) => `${Math.min(100, Math.max(0, (value / duration) * 100))}%`;
  return (
    <div className="timeline-strip">
      <div className="timeline-strip__head">
        <span>Sampled timeline</span>
        <span>
          {formatFixed(duration, 2)} s · {frameTimes.length} sampled frames · {segments.length} segments
        </span>
      </div>
      <div className="timeline-strip__track">
        {segments.map((segment) => (
          <button
            key={segment.segment_id}
            type="button"
            className="timeline-strip__seg"
            style={{
              left: pct(segment.start_timestamp_seconds),
              width: pct(Math.max(0, segment.end_timestamp_seconds - segment.start_timestamp_seconds)),
            }}
            title={`${segment.segment_id} · ${formatFixed(segment.start_timestamp_seconds, 2)}–${formatFixed(segment.end_timestamp_seconds, 2)} s · mean ${formatFixed(segment.mean_uncalibrated_score, 4)} (uncalibrated)`}
            aria-label={`Seek to ${formatFixed(segment.start_timestamp_seconds, 2)} seconds, segment ${segment.segment_id}, mean uncalibrated score ${formatFixed(segment.mean_uncalibrated_score, 4)}`}
            onClick={() => onSeek(segment.start_timestamp_seconds)}
          />
        ))}
        {frameTimes.map((time, index) => (
          <span key={`${time}-${index}`} className="timeline-strip__frame" style={{ left: pct(time) }} aria-hidden="true" />
        ))}
      </div>
      <div className="timeline-strip__labels" aria-hidden="true">
        <span>0.00 s</span>
        <span>{formatFixed(duration, 2)} s</span>
      </div>
      <p className="timeline-strip__caption">
        Blocks are segments decoded from uncalibrated scores — not verified manipulation intervals.
        Select a block to seek the preview; dots mark sampled frame timestamps.
      </p>
    </div>
  );
}

function ClipBlock({ entry }) {
  const clip = entry.clip || {};
  const localization = entry.localization || {};
  const frames = (localization.frame_indices || []).map((frameIndex, index) => ({
    frameIndex,
    timestamp: localization.timestamps_seconds?.[index],
    logit: localization.frame_logits?.[index],
    score: localization.frame_scores?.[index],
  }));
  const segments = localization.segments || [];

  return (
    <details className="clip-block" open>
      <summary>
        <span className="mono">{clip.clip_id || localization.clip_id}</span>
        <span className="clip-block__meta">
          {clip.start_seconds !== undefined ? `${formatFixed(clip.start_seconds, 2)}s – ${formatFixed(clip.end_seconds, 2)}s` : "interval unavailable"}
          {" · "}
          {clip.frame_count || frames.length} frames
        </span>
        <StatusPill status={localization.status || "UNAVAILABLE"} />
      </summary>
      <div className="clip-block__body">
        <ScoreTrace frames={frames.filter((frame) => typeof frame.score === "number")} />
        <div className="table-wrap">
          <table className="data-table data-table--compact">
            <caption className="sr-only">Sampled frame scores for {clip.clip_id}</caption>
            <thead>
              <tr>
                <th scope="col">Frame</th>
                <th scope="col" className="num">Timestamp</th>
                <th scope="col" className="num">Raw logit</th>
                <th scope="col" className="num">Uncalibrated score</th>
              </tr>
            </thead>
            <tbody>
              {frames.map((frame) => (
                <tr key={frame.frameIndex}>
                  <td className="mono">{frame.frameIndex}</td>
                  <td className="num mono">{frame.timestamp !== undefined ? `${formatFixed(frame.timestamp, 3)} s` : "—"}</td>
                  <td className="num mono">{formatFixed(frame.logit, 6)}</td>
                  <td className="num mono">{formatFixed(frame.score, 6)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {segments.length ? (
          <div className="table-wrap">
            <table className="data-table data-table--compact">
              <caption className="sr-only">Suspicious temporal segments</caption>
              <thead>
                <tr>
                  <th scope="col">Segment</th>
                  <th scope="col">Frames</th>
                  <th scope="col" className="num">Interval</th>
                  <th scope="col" className="num">Mean score</th>
                  <th scope="col" className="num">Max score</th>
                  <th scope="col">Status</th>
                </tr>
              </thead>
              <tbody>
                {segments.map((segment) => (
                  <tr key={segment.segment_id}>
                    <td className="mono">{segment.segment_id}</td>
                    <td className="mono">{segment.start_frame_index}–{segment.end_frame_index}</td>
                    <td className="num mono">
                      {segment.start_timestamp_seconds !== null && segment.start_timestamp_seconds !== undefined
                        ? `${formatFixed(segment.start_timestamp_seconds, 2)}–${formatFixed(segment.end_timestamp_seconds, 2)} s`
                        : "—"}
                    </td>
                    <td className="num mono">{formatFixed(segment.mean_uncalibrated_score, 6)}</td>
                    <td className="num mono">{formatFixed(segment.max_uncalibrated_score, 6)}</td>
                    <td><StatusPill status={segment.status} /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted-note">No suspicious temporal segment was reported for this clip. This does not establish authenticity.</p>
        )}
        {localization.frame_score_boundary ? <p className="claim-note">{localization.frame_score_boundary}</p> : null}
      </div>
    </details>
  );
}

export default function VideoReport({ payload, previewUrl }) {
  const [rawOpen, setRawOpen] = useState(false);
  const videoRef = useRef(null);
  const seekPreview = (seconds) => {
    const element = videoRef.current;
    if (!element) return;
    element.currentTime = seconds;
    element.play?.().catch?.(() => {});
  };
  const video = payload.video || {};
  const processing = payload.processing || {};
  const sampling = processing.sampling || {};
  const readiness = payload.model_readiness || [];
  const clips = payload.temporal_detail?.clips || [];
  const evidence = payload.evidence || [];

  return (
    <div className="forensic-report">
      <section className="report-section" aria-labelledby="video-result">
        <div className="video-result-head">
          <div>
            <p className="eyebrow">Experimental response</p>
            <h2 id="video-result">Video forensic run</h2>
            <p className="muted-note mono">request {payload.request_id}</p>
          </div>
          <StatusPill status={payload.status} />
        </div>

        <Alert tone="warning" title={`Verdict unavailable · ${payload.capability_status}`}>
          <p>{payload.verdict_unavailable_reason}</p>
        </Alert>

        {previewUrl ? (
          <>
            <video ref={videoRef} className="video-preview" src={previewUrl} controls playsInline aria-label={`Uploaded video: ${payload.filename}`} />
            <TimelineStrip clips={clips} duration={video.duration_seconds} onSeek={seekPreview} />
          </>
        ) : null}

        <KeyValue
          columns={4}
          items={[
            { label: "File", value: payload.filename },
            { label: "Duration", value: video.duration_seconds !== undefined ? `${formatFixed(video.duration_seconds, 2)} s` : "—" },
            { label: "Resolution", value: video.width && video.height ? `${video.width} × ${video.height}` : "—", mono: true },
            { label: "FPS", value: formatFixed(video.fps, 2), mono: true },
            { label: "Frames", value: formatInt(video.frame_count), mono: true },
            { label: "Codec", value: video.codec || "—", mono: true },
            { label: "Audio stream", value: video.audio_stream_present === true ? "Present" : video.audio_stream_present === false ? "Absent" : "Unknown" },
            { label: "Source SHA-256", value: video.source_sha256 || "—", mono: true },
          ]}
        />
        {Array.isArray(payload.warnings) && payload.warnings.length ? (
          <ul className="evidence-list">
            {payload.warnings.map((warning) => <li key={warning}>{warning}</li>)}
          </ul>
        ) : null}
      </section>

      <section className="report-section" aria-labelledby="video-readiness">
        <SectionHeader
          id="video-readiness"
          eyebrow="Model identity"
          title="Readiness"
          description="Readiness states are reported per model role. No role is claimed as trained or validated."
        />
        <div className="table-wrap">
          <table className="data-table data-table--compact">
            <caption className="sr-only">Model readiness records</caption>
            <thead>
              <tr>
                <th scope="col">Role</th>
                <th scope="col">Model</th>
                <th scope="col">Architecture</th>
                <th scope="col">Readiness</th>
                <th scope="col">Checkpoint</th>
                <th scope="col">Trained</th>
                <th scope="col">Validated</th>
              </tr>
            </thead>
            <tbody>
              {readiness.map((record) => (
                <tr key={record.role}>
                  <td className="mono">{record.role}</td>
                  <td className="mono">{record.model_id}</td>
                  <td>{record.architecture}</td>
                  <td><StatusPill status={record.readiness} /></td>
                  <td className="mono">{record.checkpoint_loaded ? basename(record.checkpoint_path) : "Not loaded"}</td>
                  <td>{record.trained_claim ? "Yes" : "No"}</td>
                  <td>{record.validated_claim ? "Yes" : "No"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="report-section" aria-labelledby="video-processing">
        <SectionHeader id="video-processing" eyebrow="Pipeline" title="Sampling and processing" />
        <KeyValue
          columns={4}
          items={[
            { label: "Validation", value: <StatusPill status={processing.validation_status} /> },
            { label: "Strategy", value: sampling.sampling_config?.strategy || "—", mono: true },
            { label: "Max frames", value: String(sampling.sampling_config?.max_frames ?? "—"), mono: true },
            { label: "Sampled frames", value: String(sampling.frame_count ?? processing.sampled_frame_count ?? "—"), mono: true },
            { label: "Clips", value: String(processing.clip_count ?? "—"), mono: true },
            { label: "Clip length", value: String(clips[0]?.clip?.clip_length ?? "—"), mono: true },
            { label: "Stride", value: String(clips[0]?.clip?.stride ?? "—"), mono: true },
            { label: "Score threshold", value: formatFixed(processing.decoder_config?.score_threshold, 4), mono: true },
          ]}
        />
        <p className="claim-note">{processing.decoder_config?.threshold_space || "uncalibrated_sigmoid_score"}</p>
      </section>

      <section className="report-section" aria-labelledby="video-clips">
        <SectionHeader
          id="video-clips"
          eyebrow="Temporal evidence"
          title="Clips and localization"
          description="Frame timestamps and scores exactly as returned. Segments are decoded from uncalibrated scores."
        />
        {clips.length ? (
          clips.map((entry) => <ClipBlock key={entry.clip?.clip_id || entry.localization?.clip_id} entry={entry} />)
        ) : (
          <p className="muted-note">No temporal clip records were returned.</p>
        )}
      </section>

      <section className="report-section" aria-labelledby="video-evidence">
        <SectionHeader id="video-evidence" eyebrow="Evidence ledger" title="Evidence items" />
        {evidence.length ? (
          <div className="table-wrap">
            <table className="data-table data-table--compact">
              <caption className="sr-only">Evidence items returned for this video</caption>
              <thead>
                <tr>
                  <th scope="col">Kind</th>
                  <th scope="col">Description</th>
                  <th scope="col" className="num">Frame</th>
                  <th scope="col" className="num">Timestamp</th>
                  <th scope="col">Provenance</th>
                </tr>
              </thead>
              <tbody>
                {evidence.map((item, index) => (
                  <tr key={`${item.kind}-${index}`}>
                    <td className="mono">{item.kind}</td>
                    <td className="data-table__wrap">{item.description}</td>
                    <td className="num mono">{item.frame_index ?? "—"}</td>
                    <td className="num mono">{item.timestamp_seconds !== null && item.timestamp_seconds !== undefined ? `${formatFixed(item.timestamp_seconds, 2)} s` : "—"}</td>
                    <td className="mono data-table__wrap">{item.provenance}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted-note">No evidence items were returned. Absence of evidence is not evidence of authenticity.</p>
        )}
      </section>

      <section className="report-section">
        <p className="claim-note">{payload.claim_boundary}</p>
        <button type="button" className="btn btn--ghost btn--sm" onClick={() => setRawOpen((current) => !current)}>
          <Icon name={rawOpen ? "chevronDown" : "chevronRight"} size={14} />
          {rawOpen ? "Hide raw response" : "Show raw response"}
        </button>
        {rawOpen ? <JsonTree data={payload} defaultOpen={1} /> : null}
      </section>
    </div>
  );
}
