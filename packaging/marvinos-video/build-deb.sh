#!/usr/bin/env bash
# Build marvinos-video as a local .deb.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PKG_NAME="marvinos-video"
VERSION="${MARVINOS_VIDEO_VERSION:-$(date +%Y.%m.%d.%H%M)}"
ARCH="$(dpkg --print-architecture)"
OUT_DIR="${ROOT}/dist"
STAGE="${OUT_DIR}/.${PKG_NAME}-stage"
PREFIX="${STAGE}/opt/${PKG_NAME}"
DEBIAN_DIR="${STAGE}/DEBIAN"

rm -rf "${STAGE}"
mkdir -p \
  "${PREFIX}/src" \
  "${PREFIX}/models" \
  "${PREFIX}/bin" \
  "${STAGE}/usr/bin" \
  "${STAGE}/usr/share/applications" \
  "${STAGE}/usr/share/icons/hicolor/512x512/apps" \
  "${STAGE}/usr/share/doc/${PKG_NAME}" \
  "${DEBIAN_DIR}" \
  "${OUT_DIR}"
chmod 0755 "${STAGE}"

if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
  echo "Missing ${ROOT}/.venv. Run ./scripts/setup_venv.sh first." >&2
  exit 1
fi

"${ROOT}/.venv/bin/python" -c "from diffusers import MagCacheConfig" || {
  echo "The venv's Diffusers has no MagCache. Run ./scripts/setup_venv.sh again." >&2
  exit 1
}
PYTHONPATH="${ROOT}/src" PYTHONDONTWRITEBYTECODE=1 "${ROOT}/.venv/bin/python" -c "
import sys
from marvinos_video.models import DEFAULT_MODEL
from marvinos_video.speed import load_calibration
sys.exit(0 if load_calibration(DEFAULT_MODEL) else 'Missing or stale MagCache calibration.')
"

cp -a "${ROOT}/src/marvinos_video" "${PREFIX}/src/"
find "${PREFIX}/src" -type d -name '__pycache__' -prune -exec rm -rf {} +
find "${PREFIX}/src" -type f -name '*.pyc' -delete

# Copy the private environment, then point it at the installed prefix.
cp -a "${ROOT}/.venv" "${PREFIX}/.venv"
"${ROOT}/.venv/bin/python" - <<PY
from pathlib import Path
old = "${ROOT}/.venv/bin/python"
new = "/opt/${PKG_NAME}/.venv/bin/python"
bindir = Path("${PREFIX}/.venv/bin")
for path in bindir.iterdir():
    if not path.is_file() or path.is_symlink():
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    if text.startswith("#!") and old in text.splitlines()[0]:
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
    elif "VIRTUAL_ENV=" in text and "${ROOT}/.venv" in text:
        path.write_text(text.replace("${ROOT}/.venv", "/opt/${PKG_NAME}/.venv"), encoding="utf-8")
cfg = Path("${PREFIX}/.venv/pyvenv.cfg")
cfg.write_text(cfg.read_text(encoding="utf-8").replace("${ROOT}/.venv", "/opt/${PKG_NAME}/.venv"), encoding="utf-8")
PY

# Weights are larger than a Debian ar member can hold. Install them with the fetch helper.
mkdir -p "${PREFIX}/models"
install -m 0755 "${ROOT}/scripts/fetch_model.sh" "${PREFIX}/bin/fetch-model"
install -m 0755 "${ROOT}/scripts/fetch_model.sh" "${STAGE}/usr/bin/marvinos-video-fetch-model"

# No args opens the GTK window. generate/ready/worker use the private venv.
cat > "${STAGE}/usr/bin/marvinos-video" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
ROOT="/opt/marvinos-video"
export MARVINOS_VIDEO_ROOT="${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ $# -eq 0 ]]; then
  exec python3 -m marvinos_video ui
fi
if [[ "${1}" == "ui" ]]; then
  shift
  exec python3 -m marvinos_video ui "$@"
fi
if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
  echo "MarvinOS Video generation environment is missing." >&2
  exit 1
fi
exec "${ROOT}/.venv/bin/python" -m marvinos_video "$@"
EOF
chmod 0755 "${STAGE}/usr/bin/marvinos-video"

install -m 0644 "${ROOT}/LICENSE" "${STAGE}/usr/share/doc/${PKG_NAME}/copyright"
install -m 0644 "${ROOT}/AS-IS.txt" "${STAGE}/usr/share/doc/${PKG_NAME}/AS-IS.txt"
install -m 0644 "${ROOT}/README.md" "${STAGE}/usr/share/doc/${PKG_NAME}/README.md"
install -m 0644 "${ROOT}/docs/file-api.md" "${STAGE}/usr/share/doc/${PKG_NAME}/file-api.md"
install -m 0644 "${ROOT}/docs/licenses.md" "${STAGE}/usr/share/doc/${PKG_NAME}/licenses.md"
# MagCache ships inside Diffusers, so its Apache 2.0 license goes with the package.
install -m 0644 "${ROOT}"/.venv/lib/python3*/site-packages/diffusers-*.dist-info/licenses/LICENSE \
  "${STAGE}/usr/share/doc/${PKG_NAME}/LICENSE.diffusers"

sed "s|@EXEC@|/usr/bin/marvinos-video|" "${ROOT}/data/com.marvinos.Video.desktop.in" \
  > "${STAGE}/usr/share/applications/com.marvinos.Video.desktop"
chmod 0644 "${STAGE}/usr/share/applications/com.marvinos.Video.desktop"

convert "${ROOT}/artwork/marvinos-video.png" -background none -gravity center \
  -resize 512x512 -extent 512x512 \
  "${STAGE}/usr/share/icons/hicolor/512x512/apps/marvinos-video.png"
chmod 0644 "${STAGE}/usr/share/icons/hicolor/512x512/apps/marvinos-video.png"

INSTALLED_SIZE="$(du -sk "${STAGE}/opt" "${STAGE}/usr" | awk '{sum+=$1} END {print sum}')"
cat > "${DEBIAN_DIR}/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: video
Priority: optional
Architecture: ${ARCH}
Maintainer: MarvinOS <https://github.com/MarvinOS-online>
Homepage: https://github.com/MarvinOS-online/MarvinOS-Video
Installed-Size: ${INSTALLED_SIZE}
Depends: python3, python3-gi, gir1.2-gtk-4.0, gir1.2-adw-1, ffmpeg, imagemagick
Description: MarvinOS local video generation
 Create short videos on this computer with an Apache-licensed checkpoint.
 The generator does not listen on a network port.
EOF

cat > "${DEBIAN_DIR}/postinst" <<'EOF'
#!/bin/sh
set -e
chmod -R a+rX /opt/marvinos-video || true
if [ -x /opt/marvinos-video/.venv/bin/python ]; then
  chmod a+rx /opt/marvinos-video/.venv/bin/python || true
fi
if [ ! -f /opt/marvinos-video/models/wan2.1-t2v-1.3b/model_index.json ]; then
  if ! /usr/bin/marvinos-video-fetch-model; then
    echo "MarvinOS Video weights are not installed yet. Run marvinos-video-fetch-model." >&2
  fi
fi
chmod -R a+rX /opt/marvinos-video/models || true
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
exit 0
EOF
chmod 0755 "${DEBIAN_DIR}/postinst"

find "${STAGE}" -type d -exec chmod 0755 {} \;
DEB="${OUT_DIR}/${PKG_NAME}_${VERSION}_${ARCH}.deb"
# Keep dpkg-deb temp files off tmpfs; this package includes a large venv.
export TMPDIR="${OUT_DIR}/.tmp"
mkdir -p "${TMPDIR}"
dpkg-deb --root-owner-group -Zzstd --build "${STAGE}" "${DEB}"
rm -rf "${STAGE}" "${TMPDIR}"
echo "built ${DEB}"
