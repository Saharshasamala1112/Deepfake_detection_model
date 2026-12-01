"""Deprecated install check; Phase 0 does not install dependencies at runtime."""

from __future__ import annotations

from install_gradcam import main


if __name__ == "__main__":
    raise SystemExit(main())
