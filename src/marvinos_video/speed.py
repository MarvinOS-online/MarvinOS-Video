"""Speed presets backed by the MagCache hook in Diffusers.

MagCache reuses the previous result on denoising steps where the output
changes very little. The schedule comes from magnitude ratios that
`scripts/calibrate_magcache.py` measured on this checkpoint. This module
stays importable from the GTK process, so it does not import torch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from marvinos_video.models import MODELS
from marvinos_video.paths import PACKAGE_DIR

CALIBRATION_DIR = PACKAGE_DIR / "magcache"


@dataclass(frozen=True)
class SpeedPreset:
    id: str
    title: str
    help: str
    max_skip_steps: int = 0
    threshold: float = 0.0
    retention_ratio: float = 0.2

    @property
    def cached(self) -> bool:
        return self.max_skip_steps > 0


# Skip limits and thresholds are settings evaluated on Wan 2.1 1.3B in the
# MagCache paper (arXiv:2506.09045, sections 4.1 and 4.3). With the ratios
# measured here, a 0.06 threshold makes both limits skip equally often.
PRESETS = {
    preset.id: preset
    for preset in (
        SpeedPreset("full", "Full quality", "Computes every step. Slowest."),
        SpeedPreset(
            "balanced",
            "Balanced",
            "Skips up to 2 steps in a row with MagCache. Faster, with small differences.",
            max_skip_steps=2,
            threshold=0.06,
        ),
        SpeedPreset(
            "fast",
            "Fast",
            "Skips up to 4 steps in a row with MagCache. Fastest, with more visible differences.",
            max_skip_steps=4,
            threshold=0.12,
        ),
    )
}

DEFAULT_SPEED = "balanced"


class SpeedError(ValueError):
    """Raised for an unknown speed preset or a missing calibration."""


def load_calibration(model_id: str) -> dict | None:
    """Return the measured ratios when they match this model's settings."""
    model = MODELS.get(model_id)
    if model is None:
        return None
    try:
        data = json.loads((CALIBRATION_DIR / f"{model_id}.json").read_text())
        ratios = [float(value) for value in data["mag_ratios"]]
        steps = int(data["steps"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if data.get("repo") != model["repo"] or steps != int(model["steps"]) or len(ratios) != steps:
        return None
    if not all(math.isfinite(value) and value > 0 for value in ratios):
        return None
    return {**data, "mag_ratios": ratios}


def available_presets(model_id: str) -> list[SpeedPreset]:
    calibrated = load_calibration(model_id) is not None
    return [preset for preset in PRESETS.values() if calibrated or not preset.cached]


def default_speed(model_id: str) -> str:
    return DEFAULT_SPEED if load_calibration(model_id) is not None else "full"


def resolve_speed(model_id: str, speed: str | None) -> SpeedPreset:
    """Pick a preset. None means the default for this model."""
    speed = (speed or "").strip().lower() or default_speed(model_id)
    preset = PRESETS.get(speed)
    if preset is None:
        raise SpeedError(f"Unknown speed: {speed}. Choose one of {', '.join(PRESETS)}.")
    if preset.cached and load_calibration(model_id) is None:
        raise SpeedError(f"Speed '{speed}' is not available for this model. Use 'full'.")
    return preset


def skip_schedule(ratios: list[float], preset: SpeedPreset) -> list[bool]:
    """Return, per step, whether MagCache will skip it."""
    skipped = [False] * len(ratios)
    if not preset.cached:
        return skipped
    first = int(preset.retention_ratio * len(ratios) + 0.5)
    ratio, error, run = 1.0, 0.0, 0
    for step in range(first, len(ratios)):
        ratio *= ratios[step]
        error += abs(1.0 - ratio)
        run += 1
        if step > 0 and error <= preset.threshold and run <= preset.max_skip_steps:
            skipped[step] = True
        else:
            ratio, error, run = 1.0, 0.0, 0
    return skipped
