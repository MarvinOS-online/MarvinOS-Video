"""Measure the MagCache magnitude ratios for one checkpoint.

Run once per checkpoint, scheduler, or step count:

    PYTHONPATH=src .venv/bin/python scripts/calibrate_magcache.py

The result is written beside the package sources and ships with the .deb.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import sys
import time
from datetime import date
from pathlib import Path

from marvinos_video.engine import NEGATIVE_PROMPT, VideoEngine
from marvinos_video.gpu_session import GpuLease
from marvinos_video.models import DEFAULT_MODEL, MODELS

CALIBRATION_PROMPT = (
    "A red sailboat glides across a calm blue lake at sunrise, "
    "pine forest on the far shore, gentle ripples on the water, wide shot"
)


def parse_ratios(text: str) -> list[list[float]]:
    return [ast.literal_eval(line) for line in text.splitlines() if line.startswith("[1.0")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=CALIBRATION_PROMPT)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    model = MODELS[args.model]
    width = args.width or int(model["width"])
    height = args.height or int(model["height"])
    frames = args.frames or int(model["frames"])
    steps = args.steps or int(model["steps"])
    out = args.out or Path(__file__).resolve().parents[1] / "src/marvinos_video/magcache" / f"{args.model}.json"

    engine = VideoEngine()
    with GpuLease() as lease:
        import diffusers
        from diffusers import MagCacheConfig

        torch = engine._ensure_torch()
        pipe = engine._ensure_pipeline(args.model, model, torch)
        pipe.transformer.enable_cache(MagCacheConfig(calibrate=True, num_inference_steps=steps))
        started = time.perf_counter()

        def on_step(_pipe, step, _t, kwargs):
            lease.check()
            sys.stderr.write(f"step {step + 1}/{steps} {time.perf_counter() - started:.0f}s\n")
            return kwargs

        captured = io.StringIO()
        # Diffusers reports calibration results on stdout, once per guidance branch.
        with contextlib.redirect_stdout(captured):
            pipe(
                prompt=args.prompt,
                negative_prompt=NEGATIVE_PROMPT,
                height=height,
                width=width,
                num_frames=frames,
                guidance_scale=float(model["guidance"]),
                num_inference_steps=steps,
                generator=torch.Generator(device="cpu").manual_seed(args.seed),
                output_type="latent",
                callback_on_step_end=on_step,
            )
        seconds = round(time.perf_counter() - started, 1)
        shift = float(pipe.scheduler.config.flow_shift)
        engine.free_gpu()

    branches = parse_ratios(captured.getvalue())
    if not branches or any(len(branch) != steps for branch in branches):
        sys.stderr.write(f"Calibration produced no usable ratios:\n{captured.getvalue()}\n")
        return 1
    ratios = [round(sum(values) / len(values), 5) for values in zip(*branches)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "model": args.model,
                "repo": model["repo"],
                "measured": date.today().isoformat(),
                "measured_with": f"diffusers {diffusers.__version__} MagCacheConfig(calibrate=True)",
                "prompt": args.prompt,
                "width": width,
                "height": height,
                "frames": frames,
                "steps": steps,
                "seed": args.seed,
                "flow_shift": shift,
                "seconds": seconds,
                "mag_ratios": ratios,
            },
            indent=2,
        )
        + "\n"
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
