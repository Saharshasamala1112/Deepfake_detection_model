/* eslint-disable react-refresh/only-export-components */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { analyzeImage, analyzeVideo, getHealth, getInvestigation } from "../lib/api";
import {
  applyTheme,
  readThemePreference,
  resolveTheme,
  systemTheme,
  writeThemePreference,
} from "../lib/theme";

const AppContext = createContext(null);

const SIDEBAR_KEY = "idg.sidebar.collapsed";

function readSidebarCollapsed() {
  try {
    return window.localStorage.getItem(SIDEBAR_KEY) === "true";
  } catch {
    return false;
  }
}

export function AppProvider({ children }) {
  const [themePreference, setThemePreferenceState] = useState(readThemePreference);
  const [resolvedTheme, setResolvedTheme] = useState(() =>
    resolveTheme(readThemePreference()),
  );
  const [sidebarCollapsed, setSidebarCollapsed] = useState(readSidebarCollapsed);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [health, setHealth] = useState({ state: "loading", data: null, error: null, checkedAt: null });
  const [analysis, setAnalysis] = useState(null);
  const [persistedView, setPersistedView] = useState(null);
  const [videoAnalysis, setVideoAnalysis] = useState(null);

  const openPersistedInvestigation = useCallback(async (id) => {
    const record = await getInvestigation(id);
    if (record?.result) {
      setPersistedView({
        result: record.result,
        file: { name: record.filename || "" },
        previewUrl: "",
        elapsedMs: 0,
        persistedId: record.id,
      });
    }
    return record;
  }, []);

  const clearPersistedView = useCallback(() => setPersistedView(null), []);

  const previewRef = useRef("");
  const videoPreviewRef = useRef("");
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
      if (videoPreviewRef.current) URL.revokeObjectURL(videoPreviewRef.current);
    };
  }, []);

  // Theme: apply persisted/system preference and track OS changes.
  useEffect(() => {
    const resolved = applyTheme(themePreference);
    setResolvedTheme(resolved);
    if (themePreference !== "system" || !window.matchMedia) return undefined;
    const query = window.matchMedia("(prefers-color-scheme: light)");
    const onChange = () => setResolvedTheme(applyTheme("system"));
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, [themePreference]);

  const setThemePreference = useCallback((preference) => {
    setThemePreferenceState(preference);
    writeThemePreference(preference);
  }, []);

  const toggleSidebar = useCallback(() => {
    setSidebarCollapsed((current) => {
      const next = !current;
      try {
        window.localStorage.setItem(SIDEBAR_KEY, String(next));
      } catch {
        /* ignore storage failures */
      }
      return next;
    });
  }, []);

  const refreshHealth = useCallback(async () => {
    setHealth((current) => ({ ...current, state: current.data ? "refreshing" : "loading" }));
    try {
      const data = await getHealth();
      if (!mountedRef.current) return;
      setHealth({ state: "online", data, error: null, checkedAt: new Date() });
    } catch (error) {
      if (!mountedRef.current) return;
      setHealth((current) => ({
        state: current.data ? "stale" : "offline",
        data: current.data,
        error,
        checkedAt: new Date(),
      }));
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    const interval = window.setInterval(refreshHealth, 45000);
    return () => window.clearInterval(interval);
  }, [refreshHealth]);

  const runImageAnalysis = useCallback(async (file, options, signal) => {
    const startedAt = performance.now();
    const result = await analyzeImage(file, options, signal);
    const elapsedMs = performance.now() - startedAt;
    if (!mountedRef.current) return result;
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    previewRef.current = URL.createObjectURL(file);
    setAnalysis({
      result,
      file: { name: file.name, size: file.size, type: file.type },
      previewUrl: previewRef.current,
      createdAt: new Date(),
      elapsedMs,
    });
    return result;
  }, []);

  const clearAnalysis = useCallback(() => {
    if (previewRef.current) {
      URL.revokeObjectURL(previewRef.current);
      previewRef.current = "";
    }
    setAnalysis(null);
  }, []);

  const runVideoAnalysis = useCallback(async (file, token, options, signal) => {
    const startedAt = performance.now();
    const result = await analyzeVideo(file, token, options, signal);
    const elapsedMs = performance.now() - startedAt;
    if (!mountedRef.current) return result;
    if (videoPreviewRef.current) URL.revokeObjectURL(videoPreviewRef.current);
    videoPreviewRef.current = URL.createObjectURL(file);
    setVideoAnalysis({
      result,
      file: { name: file.name, size: file.size, type: file.type },
      previewUrl: videoPreviewRef.current,
      createdAt: new Date(),
      elapsedMs,
    });
    return result;
  }, []);

  const clearVideoAnalysis = useCallback(() => {
    if (videoPreviewRef.current) {
      URL.revokeObjectURL(videoPreviewRef.current);
      videoPreviewRef.current = "";
    }
    setVideoAnalysis(null);
  }, []);

  const value = useMemo(
    () => ({
      themePreference,
      resolvedTheme,
      setThemePreference,
      systemTheme: systemTheme(),
      sidebarCollapsed,
      toggleSidebar,
      mobileNavOpen,
      setMobileNavOpen,
      health,
      refreshHealth,
      analysis: persistedView ?? analysis,
      runImageAnalysis,
      clearAnalysis,
      openPersistedInvestigation,
      clearPersistedView,
      videoAnalysis,
      runVideoAnalysis,
      clearVideoAnalysis,
    }),
    [
      themePreference,
      resolvedTheme,
      setThemePreference,
      sidebarCollapsed,
      toggleSidebar,
      mobileNavOpen,
      health,
      refreshHealth,
      analysis,
      persistedView,
      runImageAnalysis,
      clearAnalysis,
      openPersistedInvestigation,
      clearPersistedView,
      videoAnalysis,
      runVideoAnalysis,
      clearVideoAnalysis,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp() {
  const context = useContext(AppContext);
  if (!context) throw new Error("useApp must be used inside AppProvider");
  return context;
}
