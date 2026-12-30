"""Generation size and clip-length checks for Wan 2.1."""

from __future__ import annotations

from dataclasses import dataclass


class SizeError(ValueError):
    """Raised when a requested video size or length is not usable."""


@dataclass(frozen=True)
class VideoSpec:
    width: int
    height: int
    frames: int
    fps: int

    def label(self) -> str:
        seconds = self.frames / self.fps if self.fps else 0
        return f"{self.width}x{self.height}, {self.frames} frames, {seconds:.1f}s"


def validate_generation(
    width: int,
    height: int,
    frames: int,
    fps: int,
) -> VideoSpec:
    try:
        width = int(width)
        height = int(height)
        frames = int(frames)
        fps = int(fps)
    except (TypeError, ValueError) as exc:
        raise SizeError("Width, height, frames, and fps must be integers.") from exc
    if width < 256 or height < 256 or width > 1280 or height > 1280:
        raise SizeError("Generation size must be between 256 and 1280 pixels.")
    if width % 16 or height % 16:
        raise SizeError("Generation width and height must be multiples of 16.")
    if frames < 17 or frames > 81:
        raise SizeError("Frame count must be between 17 and 81.")
    if (frames - 1) % 4:
        raise SizeError("Frame count must be 4k+1, such as 17, 33, 49, 65, or 81.")
    if fps < 8 or fps > 24:
        raise SizeError("FPS must be between 8 and 24.")
    return VideoSpec(width=width, height=height, frames=frames, fps=fps)
