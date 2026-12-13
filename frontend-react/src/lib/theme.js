export const THEME_KEY = "idg.theme";
export const THEME_PREFERENCES = ["system", "dark", "light"];

export function systemTheme() {
  if (typeof window === "undefined" || !window.matchMedia) return "dark";
  return window.matchMedia("(prefers-color-scheme: light)").matches
    ? "light"
    : "dark";
}

export function readThemePreference() {
  try {
    const stored = window.localStorage.getItem(THEME_KEY);
    return THEME_PREFERENCES.includes(stored) ? stored : "system";
  } catch {
    return "system";
  }
}

export function resolveTheme(preference) {
  return preference === "light" || preference === "dark"
    ? preference
    : systemTheme();
}

export function applyTheme(preference) {
  const resolved = resolveTheme(preference);
  const root = document.documentElement;
  root.setAttribute("data-theme", resolved);
  root.style.colorScheme = resolved;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    meta.setAttribute("content", resolved === "light" ? "#f5f2ec" : "#0b0d10");
  }
  return resolved;
}

export function writeThemePreference(preference) {
  try {
    window.localStorage.setItem(THEME_KEY, preference);
  } catch {
    /* storage can be unavailable in locked-down browsers */
  }
}
