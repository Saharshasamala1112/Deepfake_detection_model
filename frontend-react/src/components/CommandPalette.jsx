import { useEffect, useMemo, useRef, useState } from "react";
import Icon from "./Icon";
import { NAV_ITEMS } from "../data/capabilities";

const COMMANDS = NAV_ITEMS.flatMap((item) =>
  (item.children || [item]).map((entry) => ({
    path: entry.path,
    label: entry.label,
    icon: entry.icon,
    group: entry === item && !item.children ? "Workstation" : item.label,
    badge: entry.badge || null,
  })),
);

export default function CommandPalette({ open, onClose }) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef(null);
  const panelRef = useRef(null);
  const restoreRef = useRef(null);

  const results = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    if (!normalized) return COMMANDS;
    return COMMANDS.filter((command) =>
      `${command.label} ${command.group} ${command.path}`
        .toLowerCase()
        .includes(normalized),
    );
  }, [query]);

  const clampedIndex = results.length ? Math.min(activeIndex, results.length - 1) : 0;

  useEffect(() => {
    if (!open) return;
    restoreRef.current = document.activeElement;
    const frame = window.requestAnimationFrame(() => {
      setQuery("");
      setActiveIndex(0);
      inputRef.current?.focus();
    });
    return () => window.cancelAnimationFrame(frame);
  }, [open]);

  useEffect(() => {
    if (!open) {
      const target = restoreRef.current;
      if (target && typeof target.focus === "function" && document.contains(target)) {
        target.focus({ preventScroll: true });
      }
    }
  }, [open]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const go = (path) => {
    onClose();
    window.location.hash = path;
  };

  const onKeyDown = (event) => {
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActiveIndex((clampedIndex + 1) % Math.max(1, results.length));
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActiveIndex((clampedIndex - 1 + results.length) % Math.max(1, results.length));
    } else if (event.key === "Enter") {
      event.preventDefault();
      const target = results[clampedIndex];
      if (target) go(target.path);
    } else if (event.key === "Tab") {
      event.preventDefault();
      inputRef.current?.focus();
    }
  };

  const activeId = results[clampedIndex]
    ? `command-${results[clampedIndex].path.replace(/\W/g, "-")}`
    : undefined;

  return (
    <div className="command-overlay" role="presentation">
      <button
        type="button"
        className="command-overlay__backdrop"
        aria-label="Close quick jump"
        tabIndex={-1}
        onClick={onClose}
      />
      <div
        ref={panelRef}
        className="command-panel"
        role="dialog"
        aria-modal="true"
        aria-label="Quick jump"
      >
        <div className="command-search">
          <Icon name="search" size={18} className="command-search__icon" />
          <input
            ref={inputRef}
            className="command-search__input"
            type="text"
            role="combobox"
            aria-expanded="true"
            aria-controls="command-list"
            aria-activedescendant={activeId}
            aria-autocomplete="list"
            placeholder="Jump to a screen…"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setActiveIndex(0);
            }}
            onKeyDown={onKeyDown}
            autoComplete="off"
            spellCheck="false"
          />
          <kbd className="command-search__kbd">Esc</kbd>
        </div>

        <ul className="command-list" id="command-list" role="listbox" aria-label="Workspace screens">
          {results.length === 0 ? (
            <li className="command-empty">No screen matches “{query}”.</li>
          ) : (
            results.map((command, index) => (
              <li
                key={command.path}
                id={`command-${command.path.replace(/\W/g, "-")}`}
                role="option"
                aria-selected={index === clampedIndex}
                className={`command-item ${index === clampedIndex ? "is-active" : ""}`.trim()}
                onMouseMove={() => setActiveIndex(index)}
                onClick={() => go(command.path)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    go(command.path);
                  }
                }}
                tabIndex={-1}
              >
                <span className="command-item__icon">
                  <Icon name={command.icon} size={17} />
                </span>
                <span className="command-item__label">{command.label}</span>
                {command.badge ? (
                  <span className="command-item__badge">{command.badge}</span>
                ) : null}
                <span className="command-item__group">{command.group}</span>
                <Icon name="arrowRight" size={15} className="command-item__arrow" />
              </li>
            ))
          )}
        </ul>

        <div className="command-foot">
          <span><kbd>↑</kbd><kbd>↓</kbd> navigate</span>
          <span><kbd>Enter</kbd> open</span>
          <span><kbd>Esc</kbd> close</span>
        </div>
      </div>
    </div>
  );
}
