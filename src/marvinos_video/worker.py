"""Long-lived JSON-line worker for the GTK frontend."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import traceback

from marvinos_video.engine import EngineError, VideoEngine
from marvinos_video.gpu_session import GpuLockError
from marvinos_video.models import DEFAULT_MODEL, MODELS
from marvinos_video.pipeline import run_generation
from marvinos_video.sizes import SizeError


def _reply(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _watch_parent(parent: int) -> None:
    # Stop generating, and release the GPU, if the window process dies.
    while os.getppid() == parent:
        time.sleep(2.0)
    os.kill(os.getpid(), signal.SIGTERM)


def main() -> int:
    engine = VideoEngine()
    threading.Thread(target=_watch_parent, args=(os.getppid(),), daemon=True).start()
    _reply({"ok": True, "event": "ready"})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            _reply({"ok": False, "error": f"Invalid JSON: {exc}"})
            continue
        command = request.get("cmd")
        if command == "quit":
            _reply({"ok": True, "event": "bye"})
            return 0
        if command != "generate":
            _reply({"ok": False, "error": f"Unknown command: {command}"})
            continue
        try:
            spec = MODELS[DEFAULT_MODEL]
            result = run_generation(
                engine,
                model_id=str(request.get("model") or DEFAULT_MODEL),
                prompt=str(request.get("prompt") or ""),
                width=int(request.get("width") or spec["width"]),
                height=int(request.get("height") or spec["height"]),
                frames=int(request.get("frames") or spec["frames"]),
                fps=int(request.get("fps") or spec["fps"]),
                seed=int(request.get("seed") or 0),
                speed=str(request.get("speed") or "") or None,
            )
            _reply({"ok": True, "result": result})
        except (EngineError, GpuLockError, SizeError, KeyError, TypeError, ValueError) as exc:
            _reply({"ok": False, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            _reply({"ok": False, "error": str(exc)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
