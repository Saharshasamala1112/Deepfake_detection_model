import { useSyncExternalStore } from "react";

const listeners = new Set();

function readPath() {
  const raw = window.location.hash.replace(/^#/, "").trim();
  if (!raw) return "/overview";
  return raw.startsWith("/") ? raw : `/${raw}`;
}

function subscribe(callback) {
  listeners.add(callback);
  const onHash = () => callback();
  window.addEventListener("hashchange", onHash);
  return () => {
    listeners.delete(callback);
    window.removeEventListener("hashchange", onHash);
  };
}

export function navigate(path, { replace = false } = {}) {
  const target = `#${path.startsWith("/") ? path : `/${path}`}`;
  if (replace) {
    window.history.replaceState(null, "", target);
    listeners.forEach((listener) => listener());
  } else if (window.location.hash === target) {
    listeners.forEach((listener) => listener());
  } else {
    window.location.hash = target;
  }
}

export function useRoute() {
  return useSyncExternalStore(subscribe, readPath, () => "/overview");
}
