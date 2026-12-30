"""Generate one clip and write a JSON sidecar."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from marvinos_video.engine import EngineError, VideoEngine
from marvinos_video.gpu_session import GpuLease
from marvinos_video.models import model_weights_ready
from marvinos_video.paths import default_output_dir
from marvinos_video.sizes import validate_generation
from marvinos_video.speed import resolve_speed


def run_generation(
    engine: VideoEngine,
    *,
    model_id: str,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    fps: int,
    seed: int,
    output_dir: Path | None = None,
    speed: str | None = None,
) -> dict[str, object]:
    spec = validate_generation(width, height, frames, fps)
    if not prompt.strip():
        raise EngineError("Enter a prompt.")
    ready, detail = model_weights_ready(model_id)
    if not ready:
        raise EngineError(detail)
    preset = resolve_speed(model_id, speed)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(output_dir) if output_dir is not None else default_output_dir()
    folder.mkdir(parents=True, exist_ok=True)
    output_path = (folder / f"{stamp}-video-{spec.width}x{spec.height}.mp4").resolve()

    with GpuLease() as lease:
        engine.check_lease = lease.check
        try:
            report = engine.generate(
                model_id=model_id,
                prompt=prompt,
                spec=spec,
                seed=seed,
                dest=output_path,
                speed=preset.id,
            )
        except KeyboardInterrupt:
            # The process is exiting, which frees its GPU memory.
            raise
        except BaseException:
            engine.free_gpu()
            raise
        else:
            engine.free_gpu()
        finally:
            engine.check_lease = lambda: None
    result = {
        **report,
        "prompt": prompt,
        "output_path": str(output_path),
        "path": str(output_path),
    }
    sidecar = output_path.with_suffix(".json")
    sidecar.write_text(json.dumps(result, indent=2) + "\n")
    return result
