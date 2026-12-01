"""Manual smoke script for the image model.

Use pytest for automated verification; this script is kept for convenience.
"""

from __future__ import annotations

import argparse
import json

import torch

from core.checkpoint import CheckpointError, load_model_checkpoint
from core.model import DeepfakeModel


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    model = DeepfakeModel(pretrained=False)
    try:
        loaded = load_model_checkpoint(model, path=args.checkpoint, device=torch.device("cpu"))
    except CheckpointError as exc:
        print(json.dumps({"status": "blocked", "error": str(exc)}, indent=2))
        return 2

    print(
        json.dumps(
            {
                "status": "ok",
                "checkpoint": str(loaded.checkpoint_path),
                "selection_reason": loaded.selection_reason,
                "parameters": sum(p.numel() for p in model.parameters()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
