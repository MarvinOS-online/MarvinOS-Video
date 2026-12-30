#!/usr/bin/env bash
# Fetch the Apache-2.0 Wan 2.1 T2V 1.3B weights into the install model directory.
set -euo pipefail

ROOT="${MARVINOS_VIDEO_ROOT:-/opt/marvinos-video}"
DEST="${ROOT}/models/wan2.1-t2v-1.3b"
PYTHON="${ROOT}/.venv/bin/python"

if [[ ! -x "${PYTHON}" ]]; then
  echo "MarvinOS Video generation environment is missing." >&2
  exit 1
fi

mkdir -p "${DEST}"
"${PYTHON}" - <<PY
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

dest = Path("${DEST}")
snapshot_download(
    repo_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    local_dir=str(dest),
    ignore_patterns=["assets/*", "examples/*"],
)
# The Diffusers conversion card is Apache 2.0. The license text lives on the
# original checkpoint repo, so copy it beside the local weights.
license_path = dest / "LICENSE.txt"
if not license_path.is_file():
    downloaded = hf_hub_download(
        repo_id="Wan-AI/Wan2.1-T2V-1.3B",
        filename="LICENSE.txt",
        local_dir=str(dest),
    )
    Path(downloaded).replace(license_path)
print(dest)
PY
