import { timestampSlug } from "./format";

export function downloadBlob(filename, content, type = "application/json") {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const LOCAL_PATH_KEY = /(^|_)(path|dir|directory|checkpoint)$/i;

function isAbsoluteLocalPath(value) {
  return typeof value === "string" && (value.startsWith("/") || /^[A-Za-z]:[\\/]/.test(value));
}

export function stripLocalPaths(value, key = "") {
  if (Array.isArray(value)) return value.map((entry) => stripLocalPaths(entry, key));
  if (value && typeof value === "object") {
    return Object.fromEntries(
      Object.entries(value).map(([entryKey, entry]) => [
        entryKey,
        stripLocalPaths(entry, entryKey),
      ]),
    );
  }
  if (LOCAL_PATH_KEY.test(key) && isAbsoluteLocalPath(value)) {
    return "[local path withheld in export]";
  }
  return value;
}

export function buildImageReport(result, fileMeta, health) {
  return stripLocalPaths({
    export_schema: "indicdeepguard_client_forensic_export_v1",
    export_generated_at: new Date().toISOString(),
    export_notice:
      "Client-side serialization of one live /analyze response. The classifier score is sigmoid(logit), uncalibrated and not a validated authenticity probability. This export is experimental and is not a research evaluation result.",
    tool: health
      ? { project: health.project, version: health.version, device: health.device }
      : null,
    input: fileMeta
      ? { filename: fileMeta.name, size_bytes: fileMeta.size, mime_type: fileMeta.type }
      : null,
    response: result,
  });
}

export function buildDatasetReport(registryMeta, datasets) {
  return {
    export_schema: "indicdeepguard_dataset_governance_export_v1",
    export_generated_at: new Date().toISOString(),
    export_notice:
      "Generated client-side from the committed data_engineering/dataset_registry.json snapshot. No download, licence acceptance or access request is performed by this interface.",
    registry: registryMeta,
    datasets,
  };
}

export function buildVideoReport(result, fileMeta, health) {
  return stripLocalPaths({
    export_schema: "indicdeepguard_client_video_export_v1",
    export_generated_at: new Date().toISOString(),
    export_notice:
      "Client-side serialization of one live experimental /analyze/video response. No verdict is produced or inferred. Scores are uncalibrated sigmoid outputs from models that are not trained and independently validated. This export is experimental and is not a research evaluation result.",
    tool: health
      ? { project: health.project, version: health.version, device: health.device }
      : null,
    input: fileMeta
      ? { filename: fileMeta.name, size_bytes: fileMeta.size, mime_type: fileMeta.type }
      : null,
    response: result,
  });
}

export function downloadImageReport(result, fileMeta, health) {
  downloadBlob(
    `indicdeepguard-image-report-${timestampSlug()}.json`,
    JSON.stringify(buildImageReport(result, fileMeta, health), null, 2),
  );
}

export function downloadVideoReport(result, fileMeta, health) {
  downloadBlob(
    `indicdeepguard-video-report-${timestampSlug()}.json`,
    JSON.stringify(buildVideoReport(result, fileMeta, health), null, 2),
  );
}

export function downloadDatasetReport(registryMeta, datasets) {
  downloadBlob(
    `indicdeepguard-dataset-governance-${timestampSlug()}.json`,
    JSON.stringify(buildDatasetReport(registryMeta, datasets), null, 2),
  );
}
