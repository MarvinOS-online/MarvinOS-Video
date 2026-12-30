"""Install and checkout paths for the video runtime."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
_DEFAULT_ROOT = SRC_DIR.parent
ROOT = (
    Path(os.environ["MARVINOS_VIDEO_ROOT"]).expanduser().resolve()
    if os.environ.get("MARVINOS_VIDEO_ROOT")
    else _DEFAULT_ROOT
)
REPO_ROOT = ROOT
MODEL_DIR = ROOT / "models"
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"
INSTALLED_ROOT = Path("/opt/marvinos-video")


def default_output_dir() -> Path:
    override = (os.environ.get("MARVINOS_VIDEO_OUTPUT_DIR") or "").strip()
    if override:
        return Path(override).expanduser()
    if ROOT == INSTALLED_ROOT or ROOT == INSTALLED_ROOT.resolve():
        home = Path(os.environ.get("HOME") or Path.home())
        return home / ".cache" / "marvinos-video" / "outputs"
    return ROOT / "outputs"


OUTPUT_DIR = default_output_dir()
