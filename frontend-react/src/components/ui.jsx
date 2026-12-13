import { useState } from "react";
import Icon from "./Icon";

const TONE_BY_STATUS = {
  "IMPLEMENTED AND TESTED": "success",
  "IMPLEMENTED BUT NOT TESTED": "warning",
  "PARTIALLY IMPLEMENTED": "warning",
  SUCCESS: "success",
  COMPLETED: "success",
  PRESENT: "success",
  LOCAL: "success",
  REAL: "success",
  ONLINE: "success",
  READY: "success",
  BLOCKED: "danger",
  ERROR: "danger",
  FAKE: "danger",
  FAILED: "danger",
  UNAVAILABLE: "warning",
  "NOT SUPPORTED": "warning",
  NOT_SUPPORTED: "warning",
  INCONCLUSIVE: "warning",
  EXPERIMENTAL: "warning",
  PARTIAL: "warning",
  REQUEST_REQUIRED: "warning",
  REGISTRATION_REQUIRED: "warning",
  AGREEMENT_REQUIRED: "warning",
  TERMS_REQUIRED: "warning",
  PUBLIC_DOWNLOAD: "warning",
  PUBLIC_DOWNLOAD_TERMS_REQUIRED: "warning",
  AWS_ACCOUNT_AND_IAM_REQUIRED: "warning",
  DATA_OWNER_APPROVAL_REQUIRED: "warning",
  SOURCE_SELECTION_REQUIRED: "warning",
  PLATFORM_OR_REQUEST_REQUIRED: "warning",
  VERIFIED_SOURCE_LINK: "warning",
  "NOT IMPLEMENTED": "muted",
  NOT_IMPLEMENTED: "muted",
  NOT_PRESENT: "muted",
  UNKNOWN: "muted",
  UNDEFINED: "muted",
  "NOT RUN": "muted",
  NOT_RUN: "muted",
};

export function StatusPill({ status, label, tone }) {
  const key = String(status ?? "UNKNOWN").toUpperCase();
  const resolvedTone = tone || TONE_BY_STATUS[key] || "muted";
  return (
    <span className={`status-pill status-pill--${resolvedTone}`}>
      <span className="status-pill__dot" aria-hidden="true" />
      {label || String(status ?? "UNKNOWN").replace(/_/g, " ")}
    </span>
  );
}

export function Meter({ value, threshold, label, tone = "accent" }) {
  const safe = typeof value === "number" && Number.isFinite(value)
    ? Math.min(1, Math.max(0, value))
    : null;
  const thresholdSafe = typeof threshold === "number" && Number.isFinite(threshold)
    ? Math.min(1, Math.max(0, threshold))
    : null;
  return (
    <div className={`meter meter--${tone}`}>
      <div
        className="meter__track"
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={safe === null ? undefined : Math.round(safe * 100)}
        aria-label={label}
      >
        <div className="meter__fill" style={{ width: `${(safe ?? 0) * 100}%` }} />
        {thresholdSafe !== null ? (
          <div
            className="meter__threshold"
            style={{ left: `${thresholdSafe * 100}%` }}
            title={`Decision threshold ${(thresholdSafe * 100).toFixed(1)}%`}
          />
        ) : null}
      </div>
    </div>
  );
}

export function Alert({ tone = "info", title, children, icon }) {
  const iconName = icon || (tone === "danger" ? "alert" : tone === "success" ? "check" : tone === "warning" ? "alert" : "info");
  return (
    <div className={`alert alert--${tone}`} role={tone === "danger" ? "alert" : "note"}>
      <span className="alert__icon" aria-hidden="true">
        <Icon name={iconName} size={17} />
      </span>
      <div className="alert__body">
        {title ? <p className="alert__title">{title}</p> : null}
        <div className="alert__content">{children}</div>
      </div>
    </div>
  );
}

export function EmptyState({ icon = "info", title, children, action }) {
  return (
    <div className="empty-state">
      <span className="empty-state__icon" aria-hidden="true">
        <Icon name={icon} size={26} />
      </span>
      <h3>{title}</h3>
      {children ? <div className="empty-state__body">{children}</div> : null}
      {action ? <div className="empty-state__action">{action}</div> : null}
    </div>
  );
}

export function SectionHeader({ eyebrow, title, description, actions, id }) {
  return (
    <div className="section-header">
      <div className="section-header__text">
        {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
        <h2 id={id}>{title}</h2>
        {description ? <p className="section-header__description">{description}</p> : null}
      </div>
      {actions ? <div className="section-header__actions">{actions}</div> : null}
    </div>
  );
}

export function PageHeader({ eyebrow, title, description, actions }) {
  return (
    <header className="page-header">
      <div className="page-header__text">
        {eyebrow ? <p className="eyebrow">{eyebrow}</p> : null}
        <h1>{title}</h1>
        {description ? <p className="page-header__description">{description}</p> : null}
      </div>
      {actions ? <div className="page-header__actions">{actions}</div> : null}
    </header>
  );
}

export function KeyValue({ items, columns = 2, className = "" }) {
  return (
    <dl className={`key-value key-value--cols-${columns} ${className}`.trim()}>
      {items.filter(Boolean).map((item, index) => (
        <div className="key-value__item" key={`${item.label}-${index}`}>
          <dt>{item.label}</dt>
          <dd className={item.mono ? "mono" : undefined}>{item.value ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}

export function CopyButton({ value, label = "Copy", className = "" }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };
  return (
    <button type="button" className={`btn btn--ghost btn--sm ${className}`.trim()} onClick={copy}>
      <Icon name={copied ? "check" : "copy"} size={15} />
      {copied ? "Copied" : label}
    </button>
  );
}

export function StatTile({ label, value, detail, tone = "neutral", icon }) {
  return (
    <div className={`stat-tile stat-tile--${tone}`}>
      <div className="stat-tile__head">
        <span className="stat-tile__label">{label}</span>
        {icon ? <Icon name={icon} size={16} className="stat-tile__icon" /> : null}
      </div>
      <p className="stat-tile__value">{value}</p>
      {detail ? <p className="stat-tile__detail">{detail}</p> : null}
    </div>
  );
}

function summarize(value) {
  if (Array.isArray(value)) return `Array(${value.length})`;
  if (value && typeof value === "object") return `Object(${Object.keys(value).length})`;
  return null;
}

function JsonNode({ name, value, depth = 0, defaultOpen = 2 }) {
  const summary = summarize(value);
  const [open, setOpen] = useState(depth < defaultOpen);

  if (summary === null) {
    const rendered =
      value === null ? "null" : typeof value === "string" ? `"${value}"` : String(value);
    return (
      <div className="json-node json-node--leaf">
        {name !== null ? <span className="json-key">{name}</span> : null}
        <span className={`json-value json-value--${typeof value}`}>{rendered}</span>
      </div>
    );
  }

  const entries = Array.isArray(value)
    ? value.map((entry, index) => [String(index), entry])
    : Object.entries(value);

  return (
    <div className="json-node">
      <button
        type="button"
        className="json-toggle"
        aria-expanded={open}
        onClick={() => setOpen((current) => !current)}
      >
        <Icon name={open ? "chevronDown" : "chevronRight"} size={13} />
        {name !== null ? <span className="json-key">{name}</span> : null}
        <span className="json-summary">{summary}</span>
      </button>
      {open ? (
        <div className="json-children">
          {entries.length === 0 ? <span className="json-empty">empty</span> : null}
          {entries.map(([key, entry]) => (
            <JsonNode
              key={key}
              name={key}
              value={entry}
              depth={depth + 1}
              defaultOpen={defaultOpen}
            />
          ))}
        </div>
      ) : null}
    </div>
  );
}

export function JsonTree({ data, defaultOpen = 1 }) {
  return (
    <div className="json-tree">
      <JsonNode name={null} value={data} depth={0} defaultOpen={defaultOpen} />
    </div>
  );
}

export function DefinitionList({ items, columns = 2 }) {
  return <KeyValue items={items} columns={columns} />;
}

export function WorkflowSteps({ steps, label = "Investigation progress" }) {
  return (
    <ol className="steps" aria-label={label}>
      {steps.map((step, index) => (
        <li
          key={step.label}
          className={`steps__item ${step.state === "current" ? "is-active" : step.state === "done" ? "is-done" : ""}`.trim()}
          aria-current={step.state === "current" ? "step" : undefined}
        >
          <span className="steps__num" aria-hidden="true">
            {step.state === "done" ? <Icon name="check" size={13} /> : index + 1}
          </span>
          <span>
            <span className="steps__label">{step.label}</span>
            {step.hint ? <span className="steps__hint">{step.hint}</span> : null}
          </span>
        </li>
      ))}
    </ol>
  );
}
