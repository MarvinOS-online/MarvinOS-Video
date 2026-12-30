"""Command-line entry for the frontend, worker, and one-shot generation."""

from __future__ import annotations

import argparse
import json
import os
import sys

from marvinos_video.models import DEFAULT_MODEL, MODELS, model_weights_ready
from marvinos_video.paths import MODEL_DIR, ROOT, VENV_PYTHON, default_output_dir
from marvinos_video.speed import PRESETS, available_presets, default_speed


def _reexec_in_venv() -> None:
    if not VENV_PYTHON.exists():
        raise SystemExit(f"Missing video environment: {VENV_PYTHON}")
    if os.path.realpath(sys.executable) == os.path.realpath(VENV_PYTHON):
        return
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), "-m", "marvinos_video", *sys.argv[1:]])


def _fail(message: str, code: int = 1) -> int:
    sys.stderr.write(message.rstrip() + "\n")
    return code


def _ready_report() -> dict[str, object]:
    model_ok, model_detail = model_weights_ready(DEFAULT_MODEL)
    venv_ok = VENV_PYTHON.is_file()
    ok = bool(venv_ok and model_ok)
    detail = ""
    if not venv_ok:
        detail = "MarvinOS Video generation environment is missing."
    elif not model_ok:
        detail = model_detail
    return {
        "ok": ok,
        "root": str(ROOT),
        "python": str(VENV_PYTHON),
        "model": DEFAULT_MODEL,
        "model_dir": str(MODEL_DIR / str(MODELS[DEFAULT_MODEL]["local_name"])),
        "output_dir": str(default_output_dir()),
        "speeds": [preset.id for preset in available_presets(DEFAULT_MODEL)],
        "default_speed": default_speed(DEFAULT_MODEL),
        "detail": detail,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="marvinos-video")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("ui", help="Open the GNOME frontend")
    sub.add_parser("worker", help="Run the JSON-line generation worker")
    sub.add_parser("ready", help="Report whether the installed generator can run")

    spec = MODELS[DEFAULT_MODEL]
    generate = sub.add_parser("generate", help="Generate one video")
    generate.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--width", type=int, default=int(spec["width"]))
    generate.add_argument("--height", type=int, default=int(spec["height"]))
    generate.add_argument("--frames", type=int, default=int(spec["frames"]))
    generate.add_argument("--fps", type=int, default=int(spec["fps"]))
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument(
        "--speed",
        choices=list(PRESETS),
        default=None,
        help="full computes every step; balanced and fast skip steps with MagCache (default: balanced)",
    )

    args = parser.parse_args(argv)
    command = args.command or "ui"

    if command == "ui":
        from marvinos_video.frontend.app import main as ui_main

        return ui_main(["marvinos-video"])
    if command == "ready":
        report = _ready_report()
        sys.stdout.write(json.dumps(report) + "\n")
        return 0 if report["ok"] else 1
    if command == "worker":
        _reexec_in_venv()
        from marvinos_video.worker import main as worker_main

        return worker_main()
    if command == "generate":
        _reexec_in_venv()
        from marvinos_video.engine import EngineError, VideoEngine
        from marvinos_video.pipeline import run_generation
        from marvinos_video.sizes import SizeError

        real_stdout = sys.stdout
        sys.stdout = sys.stderr
        try:
            engine = VideoEngine()
            result = run_generation(
                engine,
                model_id=args.model,
                prompt=args.prompt,
                width=args.width,
                height=args.height,
                frames=args.frames,
                fps=args.fps,
                seed=args.seed,
                speed=args.speed,
            )
        except (EngineError, SizeError, OSError, RuntimeError, ValueError) as exc:
            sys.stdout = real_stdout
            return _fail(str(exc) or "Video generation failed.")
        except Exception as exc:  # noqa: BLE001
            sys.stdout = real_stdout
            return _fail(str(exc) or "Video generation failed.")
        sys.stdout = real_stdout
        output_path = str(result.get("output_path") or "")
        if not output_path:
            return _fail("Video generation wrote no file.")
        result["output_path"] = str(os.path.abspath(output_path))
        result["path"] = result["output_path"]
        real_stdout.write(json.dumps(result) + "\n")
        return 0
    parser.print_help()
    return 1
