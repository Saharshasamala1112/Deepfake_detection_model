import { API_BASE_URL } from "./config";

const BOOLEAN_OPTIONS = [
  "forensics",
  "include_regions",
  "include_descriptors",
  "include_uncertainty",
  "include_localization",
  "include_robustness",
  "compare_transformed_prediction",
];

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

export async function analyzeImage(file, options = {}, signal) {
  const response = await fetch(buildAnalyzeUrl(options), {
    method: "POST",
    body: (() => {
      const body = new FormData();
      body.append("file", file);
      return body;
    })(),
    signal,
  });

  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`Backend returned a non-JSON response (HTTP ${response.status})`);
  }

  if (!response.ok) {
    const detail = Array.isArray(data.detail) && data.detail[0]?.msg;
    throw new Error(data.error || detail || `HTTP error ${response.status}`);
  }
  return data;
}
