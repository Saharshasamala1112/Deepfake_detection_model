"""Manual experimental video scoring script."""

from __future__ import annotations

import argparse
import json

from pipelines.video_pipeline import process_video


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("video_path")
    args = parser.parse_args()
    print(json.dumps(process_video(args.video_path), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
