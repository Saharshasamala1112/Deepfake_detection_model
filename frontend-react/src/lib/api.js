import { API_BASE_URL } from "../config";

const BOOLEAN_OPTIONS = [
  "forensics",
  "include_regions",
  "include_descriptors",
  "include_uncertainty",
  "include_localization",
  "include_robustness",
  "compare_transformed_prediction",
];

export class ApiError extends Error {
  constructor(message, { status = 0, errorType = "error", payload = null, kind = "http" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.errorType = errorType;
    this.payload = payload;
    this.kind = kind;
  }
}

function extractError(payload, fallback) {
  if (!payload || typeof payload !== "object") return fallback;
  const detail = payload.detail;
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    if (typeof detail.error === "string" && detail.error) return detail.error;
  }
  if (typeof payload.error === "string" && payload.error) return payload.error;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail) && detail[0]?.msg) {
    return detail[0].msg;
  }
  return fallback;
}

function extractErrorType(payload) {
  if (!payload || typeof payload !== "object") return "error";
  const detail = payload.detail;
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    if (typeof detail.error_type === "string" && detail.error_type) {
      return detail.error_type;
    }
  }
  if (typeof payload.error_type === "string" && payload.error_type) {
    return payload.error_type;
  }
  return "error";
}

async function requestJson(url, init = {}) {
  let response;
  try {
    response = await fetch(url, init);
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new ApiError(
      `Cannot reach the analysis service at ${API_BASE_URL}. Check that the backend is running and CORS allows this origin.`,
      { kind: "network" },
    );
  }

  let payload = null;
  const text = await response.text();
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      throw new ApiError(
        `The analysis service returned a non-JSON response (HTTP ${response.status}).`,
        { status: response.status, kind: "parse" },
      );
    }
  }

  if (!response.ok) {
    throw new ApiError(
      extractError(payload, `Request failed with HTTP ${response.status}.`),
      {
        status: response.status,
        errorType: extractErrorType(payload),
        payload,
        kind: "http",
      },
    );
  }
  return payload;
}

export function buildAnalyzeUrl(options = {}) {
  const params = new URLSearchParams();
  params.set("gradcam", options.gradcam ? "true" : "false");

  for (const key of BOOLEAN_OPTIONS) {
    if (options[key] !== undefined) {
      params.set(key, options[key] ? "true" : "false");
    }
  }

  if (options.threshold !== undefined && options.threshold !== null && options.threshold !== "") {
    params.set("threshold", String(options.threshold));
  }
  if (options.robustness_transform) {
    params.set("robustness_transform", options.robustness_transform);
  }
  if (options.robustness_value !== undefined && options.robustness_value !== null && options.robustness_value !== "") {
    params.set("robustness_value", String(options.robustness_value));
  }
  if (options.robustness_seed !== undefined) {
    params.set("robustness_seed", String(options.robustness_seed));
  }

  return `${API_BASE_URL}/analyze?${params.toString()}`;
}

export function analyzeImage(file, options = {}, signal) {
  const body = new FormData();
  body.append("file", file);
  return requestJson(buildAnalyzeUrl(options), {
    method: "POST",
    body,
    signal,
  });
}

export function analyzeVideo(file, token, options = {}, signal) {
  const params = new URLSearchParams();
  if (options.maxFrames) params.set("max_frames", String(options.maxFrames));
  if (options.samplingStrategy) params.set("sampling_strategy", options.samplingStrategy);
  if (options.samplingStep) params.set("sampling_step", String(options.samplingStep));
  if (options.startFrame) params.set("start_frame", String(options.startFrame));
  if (options.clipLength) params.set("clip_length", String(options.clipLength));
  if (options.stride) params.set("stride", String(options.stride));

  const body = new FormData();
  body.append("file", file);
  const headers = {};
  if (token) headers.Authorization = `Bearer ${token}`;

  return requestJson(`${API_BASE_URL}/analyze/video?${params.toString()}`, {
    method: "POST",
    body,
    headers,
    signal,
  });
}

export function getHealth(signal) {
  return requestJson(`${API_BASE_URL}/health`, { signal });
}

export function listInvestigations(limit = 20, signal) {
  return requestJson(`${API_BASE_URL}/investigations?limit=${limit}`, { signal });
}

export function getInvestigation(id, signal) {
  return requestJson(`${API_BASE_URL}/investigations/${encodeURIComponent(id)}`, { signal });
}

export function submitResearchContribution(payload, signal) {
  return requestJson(`${API_BASE_URL}/research/contributions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

export function listResearchContributions(limit = 20, signal) {
  return requestJson(`${API_BASE_URL}/research/contributions?limit=${limit}`, { signal });
}

function adminJson(path, token, payload) {
  return requestJson(`${API_BASE_URL}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(payload),
  });
}

export function setInvestigationRetention(id, action, reason, token) {
  return adminJson(`/investigations/${encodeURIComponent(id)}/retention`, token, { action, reason });
}

export function reviewContribution(id, payload, token) {
  return adminJson(`/research/contributions/${encodeURIComponent(id)}/review`, token, payload);
}

export function listAuditEvents(limit = 20, entityType, entityId, signal) {
  const params = new URLSearchParams({ limit: String(limit) });
  if (entityType) params.set("entity_type", entityType);
  if (entityId) params.set("entity_id", entityId);
  return requestJson(`${API_BASE_URL}/audit-events?${params.toString()}`, { signal });
}

export function getReadiness(signal) {
  return requestJson(`${API_BASE_URL}/research/readiness`, { signal });
}

export function registerEvidenceRecord(payload, token) {
  return adminJson("/evidence-records", token, payload);
}

export function listEvidenceRecords(limit = 20, signal) {
  return requestJson(`${API_BASE_URL}/evidence-records?limit=${limit}`, { signal });
}

export function artifactUrl(path) {
  if (!path) return "";
  if (/^https?:\/\//i.test(path)) return path;
  return `${API_BASE_URL}${path.startsWith("/") ? "" : "/"}${path}`;
}
