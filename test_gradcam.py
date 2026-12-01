"""Manual Grad-CAM availability check."""

from __future__ import annotations

from core.gradcam import generate_gradcam


def main() -> int:
    print("Grad-CAM implementation available:", generate_gradcam.__module__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
