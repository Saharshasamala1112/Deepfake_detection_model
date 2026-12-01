"""Command-line entry point for the Phase 0 baseline."""

from __future__ import annotations

import argparse
import json

from system.explain import explain
from system.inference import run_inference
from system.router import route_input


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run IndicDeepGuard Phase 0 inference on a local file."
    )
    parser.add_argument("path", nargs="?", help="Path to the input file")
    parser.add_argument(
        "--type",
        choices=["image", "video", "audio", "document", "webcam", "unknown"],
        help="Override extension-based routing",
    )
    parser.add_argument(
        "--no-gradcam", action="store_true", help="Skip Grad-CAM generation"
    )
    parser.add_argument(
        "--json-only", action="store_true", help="Print only the JSON result"
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    path = args.path or input("Enter file path: ").strip()
    type_ = args.type or route_input(path)
    result = run_inference(path, type_, generate_gradcam=not args.no_gradcam)

    if not args.json_only:
        print(f"Router type: {type_}")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not args.json_only:
        print(explain(result))
    return 0 if result.get("status") in {"success", "not_supported"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
