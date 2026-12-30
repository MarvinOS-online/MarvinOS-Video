"""Local Diffusers video generation. Import this only from the torch venv."""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

from marvinos_video.models import MODELS, model_weights_ready
from marvinos_video.sizes import SizeError, VideoSpec, validate_generation
from marvinos_video.speed import SpeedError, SpeedPreset, load_calibration, resolve_speed, skip_schedule

NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, "
    "still picture, messy background, three legs, walking backwards"
)


class EngineError(RuntimeError):
    """Raised when the local video engine cannot generate."""


class VideoEngine:
    def __init__(self) -> None:
        self._pipe = None
        self._model_id: str | None = None
        self._torch = None
        self._offloaded = False
        self.check_lease = lambda: None

    def generate(
        self,
        *,
        model_id: str,
        prompt: str,
        spec: VideoSpec,
        seed: int,
        dest: Path,
        speed: str | None = None,
    ) -> dict[str, object]:
        prompt = prompt.strip()
        if not prompt:
            raise EngineError("Enter a prompt.")
        try:
            spec = validate_generation(spec.width, spec.height, spec.frames, spec.fps)
        except SizeError as exc:
            raise EngineError(str(exc)) from exc
        model = MODELS.get(model_id)
        if model is None:
            raise EngineError(f"Unknown model: {model_id}")
        try:
            preset = resolve_speed(model_id, speed)
        except SpeedError as exc:
            raise EngineError(str(exc)) from exc
        calibration = load_calibration(model_id) if preset.cached else None
        ratios = calibration["mag_ratios"] if calibration else []
        steps = int(model["steps"])

        torch = self._ensure_torch()
        pipe = self._ensure_pipeline(model_id, model, torch)
        self.check_lease()
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)

        started = time.perf_counter()
        try:
            frames = self._sample(pipe, torch, prompt, spec, seed, model, preset, calibration)
        except torch.cuda.OutOfMemoryError:
            pipe = None
            self._release_pipeline(torch)
            self.check_lease()
            pipe = self._ensure_pipeline(model_id, model, torch, force_offload=True)
            try:
                frames = self._sample(pipe, torch, prompt, spec, seed, model, preset, calibration)
            except torch.cuda.OutOfMemoryError as retry_exc:
                self._release_pipeline(torch)
                raise self._memory_error(torch) from retry_exc
        try:
            from diffusers.utils import export_to_video

            export_to_video(frames, str(dest), fps=spec.fps)
        except Exception as exc:  # noqa: BLE001
            raise EngineError(f"Could not write the video file: {exc}") from exc
        if not dest.is_file() or dest.stat().st_size < 1024:
            raise EngineError("Video generation wrote no usable file.")
        return {
            "path": str(dest),
            "model": model_id,
            "width": spec.width,
            "height": spec.height,
            "frames": spec.frames,
            "fps": spec.fps,
            "seed": int(seed),
            "seconds": round(time.perf_counter() - started, 2),
            "device": torch.cuda.get_device_name(torch.cuda.current_device()),
            "offloaded": self._offloaded,
            "speed": preset.id,
            "steps": steps,
            "skipped_steps": sum(skip_schedule(ratios, preset)),
        }

    def _sample(
        self,
        pipe,
        torch,
        prompt: str,
        spec: VideoSpec,
        seed: int,
        model: dict,
        preset: SpeedPreset,
        calibration: dict | None,
    ):
        generator_device = "cpu" if self._offloaded else "cuda"
        generator = torch.Generator(device=generator_device).manual_seed(int(seed))
        if calibration is not None:
            self._enable_cache(pipe, preset, calibration)
        try:
            return pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                height=spec.height,
                width=spec.width,
                num_frames=spec.frames,
                guidance_scale=float(model["guidance"]),
                num_inference_steps=int(model["steps"]),
                generator=generator,
                callback_on_step_end=self._on_step_end,
            ).frames[0]
        finally:
            # Each run gets fresh cache state, even after a failure midway.
            if pipe.transformer.is_cache_enabled:
                pipe.transformer.disable_cache()

    def _enable_cache(self, pipe, preset: SpeedPreset, calibration: dict) -> None:
        from diffusers import MagCacheConfig

        shift = float(pipe.scheduler.config.flow_shift)
        if abs(shift - float(calibration.get("flow_shift", shift))) > 1e-6:
            raise EngineError("The speed calibration does not match this model's scheduler. Use full quality.")
        pipe.transformer.enable_cache(
            MagCacheConfig(
                threshold=preset.threshold,
                max_skip_steps=preset.max_skip_steps,
                retention_ratio=preset.retention_ratio,
                num_inference_steps=len(calibration["mag_ratios"]),
                mag_ratios=calibration["mag_ratios"],
            )
        )

    def _on_step_end(self, _pipe, _step, _timestep, callback_kwargs):
        self.check_lease()
        return callback_kwargs

    def free_gpu(self) -> None:
        """Give GPU memory back before the lease is released."""
        torch = self._torch
        if torch is None:
            return
        try:
            if self._pipe is not None and self._offloaded:
                self._pipe.maybe_free_model_hooks()
            else:
                self._release_pipeline(torch)
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"marvinos-video: could not offload the model: {exc}\n")
            self._release_pipeline(torch)
        gc.collect()
        torch.cuda.empty_cache()

    def _ensure_torch(self):
        if self._torch is not None:
            return self._torch
        try:
            import torch
        except ImportError as exc:
            raise EngineError("PyTorch is not installed in this environment.") from exc
        if not torch.cuda.is_available():
            raise EngineError("CUDA is not available for video generation.")
        self._select_compute_gpu(torch)
        self._torch = torch
        return torch

    def _select_compute_gpu(self, torch) -> None:
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            torch.cuda.set_device(0)
            return
        chosen = None
        for index in range(torch.cuda.device_count()):
            major, _minor = torch.cuda.get_device_capability(index)
            if major >= 8:
                chosen = index
                break
        if chosen is None:
            raise EngineError("No Ampere-or-newer NVIDIA GPU is visible to this PyTorch build.")
        torch.cuda.set_device(chosen)

    def _ensure_pipeline(self, model_id: str, spec: dict, torch, force_offload: bool = False):
        if (
            self._pipe is not None
            and self._model_id == model_id
            and (self._offloaded or not force_offload)
        ):
            return self._pipe
        self._release_pipeline(torch)

        from diffusers import AutoencoderKLWan, WanPipeline

        ready, detail = model_weights_ready(model_id)
        if not ready:
            raise EngineError(detail)
        source = str(spec["local_dir"])

        try:
            vae = AutoencoderKLWan.from_pretrained(source, subfolder="vae", torch_dtype=torch.float32)
            pipe = WanPipeline.from_pretrained(source, vae=vae, torch_dtype=torch.bfloat16)
            if getattr(pipe.vae, "enable_tiling", None):
                pipe.vae.enable_tiling()
            free_bytes, _total = torch.cuda.mem_get_info()
            free_mib = free_bytes / 1024**2
            forced = os.environ.get("MARVINOS_VIDEO_OFFLOAD", "").strip().lower() in {"1", "true", "yes"}
            full_gpu = os.environ.get("MARVINOS_VIDEO_FULL_GPU", "").strip().lower() in {"1", "true", "yes"}
            # Full-GPU VAE decode of an 81-frame 480p clip can exhaust a 24 GiB card.
            self._offloaded = force_offload or forced or (not full_gpu) or free_mib < 20000
            if force_offload:
                pipe.enable_sequential_cpu_offload()
            elif self._offloaded:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
        except torch.cuda.OutOfMemoryError as exc:
            self._release_pipeline(torch)
            raise self._memory_error(torch) from exc
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe
        self._model_id = model_id
        return pipe

    def _release_pipeline(self, torch) -> None:
        self._pipe = None
        self._model_id = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _memory_error(self, torch) -> EngineError:
        free_mib = 0.0
        try:
            free_mib = torch.cuda.mem_get_info()[0] / 1024**2
        except Exception:
            free_mib = 0.0
        name = "the compute GPU"
        try:
            name = torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception:
            pass
        return EngineError(
            f"{name} has {free_mib:.0f} MiB free. "
            "Video generation needs more GPU memory while another model is loaded."
        )
