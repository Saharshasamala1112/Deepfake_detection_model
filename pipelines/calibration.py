"""Calibration status for Phase 0.

A fixed sigmoid was previously applied without being fitted to held-out data.
It was never called, and applying it would be misleading. This module now
reports the capability as unavailable.
"""

from __future__ import annotations

from typing import Dict


def apply_calibration(result: Dict, *_args, **_kwargs) -> Dict:
    raise NotImplementedError(
        "Calibration is not fitted in Phase 0. Raw sigmoid probabilities are "
        "returned and must not be described as calibrated probabilities."
    )


__all__ = ["apply_calibration"]
