export const isFiniteNumber = (value) =>
  typeof value === "number" && Number.isFinite(value);

export function formatFixed(value, digits = 4) {
  return isFiniteNumber(value) ? value.toFixed(digits) : "—";
}

export function formatPercent(value, digits = 1) {
  return isFiniteNumber(value) ? `${(value * 100).toFixed(digits)}%` : "—";
}

export function formatInt(value) {
  return isFiniteNumber(value) ? Math.round(value).toLocaleString("en-IN") : "—";
}

export function formatMs(value) {
  if (!isFiniteNumber(value)) return "—";
  if (value >= 1000) return `${(value / 1000).toFixed(2)} s`;
  return `${value.toFixed(0)} ms`;
}

export function formatBytes(bytes) {
  if (!isFiniteNumber(bytes)) return "—";
  const units = ["B", "KB", "MB", "GB"];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value.toFixed(value >= 10 || index === 0 ? 0 : 1)} ${units[index]}`;
}

export function formatDateTime(value) {
  if (!value) return "—";
  const date = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString("en-IN", {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function humanizeKey(key) {
  return String(key)
    .replace(/_/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

export function shortHash(value, length = 12) {
  if (typeof value !== "string" || !value) return "—";
  return value.length > length ? `${value.slice(0, length)}…` : value;
}

export function basename(path) {
  if (typeof path !== "string" || !path) return "—";
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : path;
}

export function timestampSlug(date = new Date()) {
  const pad = (number) => String(number).padStart(2, "0");
  return [
    date.getFullYear(),
    pad(date.getMonth() + 1),
    pad(date.getDate()),
    "-",
    pad(date.getHours()),
    pad(date.getMinutes()),
    pad(date.getSeconds()),
  ].join("");
}
