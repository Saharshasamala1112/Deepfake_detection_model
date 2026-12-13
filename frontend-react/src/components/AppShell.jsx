import { useEffect, useRef, useState } from "react";
import Icon from "./Icon";
import CommandPalette from "./CommandPalette";
import { NAV_ITEMS, ROUTE_META } from "../data/capabilities";
import { useApp } from "../context/AppContext";

function BrandMark() {
  return (
    <svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true" className="brand__mark">
      <path d="M6 2h20l6 6v20a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2Z" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <path d="M26 2v6h6" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <path d="M10 20l4-8 4 12 4-8" fill="none" stroke="var(--accent)" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function HealthChip() {
  const { health, refreshHealth } = useApp();
  const map = {
    loading: { label: "Checking service", tone: "pending" },
    refreshing: { label: "API online", tone: "ok" },
    online: { label: "API online", tone: "ok" },
    stale: { label: "API unreachable", tone: "warn" },
    offline: { label: "API offline", tone: "down" },
  };
  const state = map[health.state] || map.loading;
  return (
    <button
      type="button"
      className={`health-chip health-chip--${state.tone}`}
      onClick={refreshHealth}
      title="Refresh backend service status"
    >
      <span className="health-chip__dot" aria-hidden="true" />
      <span className="health-chip__label">{state.label}</span>
    </button>
  );
}

function ThemeControl({ compact = false }) {
  const { themePreference, setThemePreference } = useApp();
  const options = [
    { id: "system", label: "Auto", icon: "monitor", title: "Follow system appearance" },
    { id: "dark", label: "Dark", icon: "moon", title: "Dark theme" },
    { id: "light", label: "Light", icon: "sun", title: "Light theme" },
  ];
  return (
    <div className={`theme-control ${compact ? "theme-control--compact" : ""}`.trim()} role="group" aria-label="Appearance">
      {options.map((option) => (
        <button
          key={option.id}
          type="button"
          className={`theme-control__option ${themePreference === option.id ? "is-active" : ""}`.trim()}
          aria-pressed={themePreference === option.id}
          onClick={() => setThemePreference(option.id)}
          title={option.title}
        >
          <Icon name={option.icon} size={15} />
          {compact ? <span className="sr-only">{option.title}</span> : <span>{option.label}</span>}
        </button>
      ))}
    </div>
  );
}

export default function AppShell({ route, children, evidence }) {
  const {
    sidebarCollapsed,
    toggleSidebar,
    mobileNavOpen,
    setMobileNavOpen,
    health,
  } = useApp();
  const closeRef = useRef(null);
  const menuRef = useRef(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const meta = ROUTE_META[route] || { title: "Not found", section: "Workspace" };

  useEffect(() => {
    setMobileNavOpen(false);
  }, [route, setMobileNavOpen]);

  useEffect(() => {
    const onKey = (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPaletteOpen((current) => !current);
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!mobileNavOpen) return undefined;
    closeRef.current?.focus();
    const onKey = (event) => {
      if (event.key === "Escape") {
        setMobileNavOpen(false);
        menuRef.current?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    document.body.classList.add("nav-open");
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.classList.remove("nav-open");
    };
  }, [mobileNavOpen, setMobileNavOpen]);

  return (
    <div className={`app-shell ${sidebarCollapsed ? "is-collapsed" : ""}`.trim()}>
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      {mobileNavOpen ? (
        <button
          type="button"
          className="nav-backdrop"
          aria-label="Close navigation"
          onClick={() => setMobileNavOpen(false)}
        />
      ) : null}

      <aside
        className={`sidebar ${mobileNavOpen ? "is-open" : ""}`.trim()}
        aria-label="Primary navigation"
      >
        <div className="sidebar__brand">
          <a className="brand" href="#/overview" aria-label="IndicDeepGuard overview">
            <BrandMark />
            <span className="brand__text">
              <span className="brand__name">IndicDeepGuard</span>
              <span className="brand__tagline">Truth requires evidence</span>
            </span>
          </a>
          <button
            ref={closeRef}
            type="button"
            className="icon-btn sidebar__close"
            aria-label="Close navigation"
            onClick={() => setMobileNavOpen(false)}
          >
            <Icon name="close" size={18} />
          </button>
        </div>

        <nav className="sidebar__nav" aria-label="Primary">
          <ul className="nav-primary">
            {NAV_ITEMS.map((item) => {
              const childPaths = item.children?.map((child) => child.path) || [];
              const parentActive = childPaths.includes(route);
              const active = route === item.path && !item.children;
              return (
                <li className="nav-primary__item" key={item.path + item.label}>
                  <a
                    href={`#${item.path}`}
                    className={`nav-link nav-link--primary ${active ? "is-active" : ""} ${parentActive && !active ? "is-parent-active" : ""}`.trim()}
                    aria-current={active ? "page" : undefined}
                    title={sidebarCollapsed ? item.label : undefined}
                  >
                    <span className="nav-link__icon">
                      <Icon name={item.icon} size={18} />
                    </span>
                    <span className="nav-link__label">{item.label}</span>
                  </a>
                  {item.children ? (
                    <ul className="nav-sub">
                      {item.children.map((child) => {
                        const childActive = route === child.path;
                        return (
                          <li key={child.path}>
                            <a
                              href={`#${child.path}`}
                              className={`nav-link nav-link--sub ${childActive ? "is-active" : ""}`.trim()}
                              aria-current={childActive ? "page" : undefined}
                              title={sidebarCollapsed ? child.label : undefined}
                            >
                              <span className="nav-link__icon">
                                <Icon name={child.icon} size={16} />
                              </span>
                              <span className="nav-link__label">{child.label}</span>
                              {child.badge ? (
                                <span className={`nav-link__badge nav-link__badge--${child.badge}`.replace(/\s+/g, "-")}>
                                  {child.badge}
                                </span>
                              ) : null}
                            </a>
                          </li>
                        );
                      })}
                    </ul>
                  ) : null}
                </li>
              );
            })}
          </ul>
        </nav>

        <div className="sidebar__footer">
          <div className="sidebar__theme">
            <p className="nav-group__label">Appearance</p>
            <ThemeControl />
          </div>
          <div className="sidebar__meta">
            <span className={`sidebar__status sidebar__status--${health.state === "online" || health.state === "refreshing" ? "ok" : "off"}`}>
              <span className="status-dot" aria-hidden="true" />
              Local deployment
            </span>
            <span className="sidebar__version">
              {health.data?.version ? `API v${health.data.version}` : "Phase 3L"}
            </span>
          </div>
        </div>
      </aside>

      <div className="app-body">
        <header className="topbar">
          <div className="topbar__left">
            <button
              ref={menuRef}
              type="button"
              className="icon-btn topbar__menu"
              aria-label="Open navigation"
              aria-expanded={mobileNavOpen}
              onClick={() => setMobileNavOpen(true)}
            >
              <Icon name="menu" size={19} />
            </button>
            <nav className="breadcrumbs" aria-label="Breadcrumb">
              <ol>
                <li>{meta.section}</li>
                <li aria-current="page">{meta.title}</li>
              </ol>
            </nav>
          </div>
          <div className="topbar__right">
            <button
              type="button"
              className="topbar__jump"
              aria-haspopup="dialog"
              aria-label="Quick jump (Control K)"
              onClick={() => setPaletteOpen(true)}
            >
              <Icon name="search" size={16} />
              <span className="topbar__jump-label">Quick jump</span>
              <kbd className="topbar__jump-kbd">Ctrl K</kbd>
            </button>
            <HealthChip />
            <div className="topbar__theme">
              <ThemeControl compact />
            </div>
            <button
              type="button"
              className="icon-btn topbar__collapse"
              aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              aria-pressed={sidebarCollapsed}
              onClick={toggleSidebar}
            >
              <Icon name={sidebarCollapsed ? "chevronRight" : "chevronLeft"} size={18} />
            </button>
          </div>
        </header>

        <div className="workspace">
          <main id="main-content" className="workspace__main" tabIndex={-1}>
            {children}
          </main>
          <aside className="evidence-panel" aria-label="Contextual evidence panel">
            <div className="evidence-panel__head">
              <span className="eyebrow">Evidence panel</span>
              <span className="evidence-panel__mark" aria-hidden="true">
                <Icon name="fingerprint" size={16} />
              </span>
            </div>
            {evidence}
          </aside>
        </div>

        <nav className="mobile-tabs" aria-label="Quick navigation">
          <a href="#/overview" className={`mobile-tab ${route === "/overview" ? "is-active" : ""}`.trim()} aria-current={route === "/overview" ? "page" : undefined}>
            <Icon name="overview" size={19} />
            <span>Overview</span>
          </a>
          <a href="#/investigate/image" className={`mobile-tab ${route.startsWith("/investigate") || route === "/multimodal" || route === "/evidence" ? "is-active" : ""}`.trim()} aria-current={route.startsWith("/investigate") ? "page" : undefined}>
            <Icon name="scan" size={19} />
            <span>Investigate</span>
          </a>
          <a href="#/research" className={`mobile-tab ${route === "/research" ? "is-active" : ""}`.trim()} aria-current={route === "/research" ? "page" : undefined}>
            <Icon name="flask" size={19} />
            <span>Research</span>
          </a>
          <a href="#/datasets" className={`mobile-tab ${route === "/datasets" ? "is-active" : ""}`.trim()} aria-current={route === "/datasets" ? "page" : undefined}>
            <Icon name="database" size={19} />
            <span>Datasets</span>
          </a>
          <button
            type="button"
            className="mobile-tab mobile-tab--more"
            onClick={() => setMobileNavOpen(true)}
            aria-label="Open all navigation"
          >
            <Icon name="menu" size={19} />
            <span>More</span>
          </button>
        </nav>

        <footer className="app-footer">
          <p>
            IndicDeepGuard · Local research workstation · Scores are uncalibrated
            sigmoid outputs, not validated authenticity probabilities.
          </p>
          <p className="app-footer__meta">No authentication · Do not expose this service publicly</p>
        </footer>
      </div>

      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
    </div>
  );
}


