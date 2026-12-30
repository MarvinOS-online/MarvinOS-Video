# Notes for coding agents (MarvinOS Video)

This tree is the local video generation package for MarvinOS.
Do **not** fold this into `marvinos-desktop`. Do **not** rebuild the ISO
from this repo.

## Debian installer

Build with `./packaging/marvinos-video/build-deb.sh`. Keep the `.deb` in
`dist/` in this tree. Do not rebuild the ISO from this repo, and do not
ask ISO to stage the package until the owner asks.

The installed command, JSON result, and readiness check are in
[`docs/file-api.md`](docs/file-api.md). File API does not call this
package yet.

## Desktop icon

The desktop app icon is [`artwork/marvinos-video.png`](artwork/marvinos-video.png).
The Debian installer must install that file as
`/usr/share/icons/hicolor/512x512/apps/marvinos-video.png`. The desktop
launcher `Icon=` must be `marvinos-video`.

## Cross-repo rule

When another MarvinOS repo must change, append a dated note to that repo's
working-tree `AGENTS.md` and tell the owner. Do not edit AIFS, ISO, umbrella,
or other sibling sources from this tree.

## Scope

- Keep a license survey that follows MarvinOS model policy: commercially
  permissible weights, Apache 2.0 or equivalent. No non-commercial,
  research-only, or revenue-capped community weights.
- The product checkpoint is Wan 2.1 T2V 1.3B Diffusers.
- Keep a GNOME frontend in this tree.
- The GTK process uses system `python3`. The generation worker uses `.venv`.

## Runtime

- Native Python venv in `.venv/` for Diffusers. The frontend uses system
  Python with GTK 4 and libadwaita. No Docker.
- Prefer the RTX 3090. Leave the display GPU alone.
- Every generation holds the shared File API GPU lease through
  `src/marvinos_video/gpu_session.py`. Do not add a second GPU lock, call
  Ollama directly, or import `marvinos_common`.
- Do not unload resident Chat / Ollama models unless a generation trial
  needs the VRAM and the owner agrees.
- Generation defaults to model CPU offload. `MARVINOS_VIDEO_OFFLOAD=1`
  forces sequential CPU offload. `MARVINOS_VIDEO_FULL_GPU=1` keeps the
  pipeline on the compute GPU when that card still has free memory.
- MagCache comes only from the hook in Diffusers. Presets live in
  `src/marvinos_video/speed.py`. After changing the checkpoint, step count,
  or scheduler, measure new ratios with `scripts/calibrate_magcache.py`.
  Do not copy code or ratio tables from `Zehong-Ma/MagCache`.
- Model downloads stay in the Hugging Face cache or `models/`. Do not
  commit weights or generated videos.

## License

MarvinOS-authored code is AGPLv3. Diffusers, Transformers, PyTorch, and
model weights keep their own licenses. Record every candidate checkpoint
in [`docs/licenses.md`](docs/licenses.md) before downloading it for a
product path.
