# MarvinOS Video

Local short-video generation for MarvinOS.

This host already has the GPU needed to try an open-weight text-to-video
model. MarvinOS model policy still applies: commercially permissible weights
only, Apache 2.0 or equivalent. The product checkpoint is Wan 2.1 T2V 1.3B.

- License survey: [`docs/licenses.md`](docs/licenses.md)
- Installed command: [`docs/file-api.md`](docs/file-api.md)

## Setup

```bash
./scripts/setup_venv.sh
MARVINOS_VIDEO_ROOT="$PWD" ./scripts/fetch_model.sh
```

The setup script installs a CUDA PyTorch wheel into `.venv/`, then Diffusers
and the rest of `requirements.txt`. Weights land in `models/` and stay out of
git.

## Smoke test

```bash
PYTHONPATH=src .venv/bin/python -m marvinos_video generate \
  --prompt "A ceramic mug on a wooden desk, steam rising, morning light" \
  --width 832 --height 480 --frames 81 --fps 16 --seed 0
```

Generation uses model CPU offload by default because an 81-frame 480p decode
can exhaust a 24 GiB card. Set `MARVINOS_VIDEO_FULL_GPU=1` only when the
compute GPU is otherwise idle and you want the whole pipeline resident.
`MARVINOS_VIDEO_OFFLOAD=1` forces offload even if full-GPU mode is requested.
Outputs land in `outputs/` and stay out of git.

## Speed

Generation uses MagCache, which skips denoising steps that change the video
very little. The first fifth of the steps always runs.

| `--speed` | Behavior |
|---|---|
| `full` | Computes all 50 steps |
| `balanced` (default) | Skips up to 2 steps in a row |
| `fast` | Skips up to 4 steps in a row, with more visible differences |

The skipping schedule comes from measurements stored in
`src/marvinos_video/magcache/`. To measure them again:

```bash
PYTHONPATH=src .venv/bin/python scripts/calibrate_magcache.py
```

## GNOME frontend

```bash
./scripts/run-ui.sh
```

The default clip is 832 × 480, 81 frames, 16 fps.

## Debian package

```bash
./packaging/marvinos-video/build-deb.sh
```

The package is written to `dist/`. Install does not add this package to the
ISO unless the owner asks.

## GPU lease

Generation takes the same File API GPU lease that Chat and Voice use, and
releases it when the clip is done. While another app holds the GPU, Generate
is unavailable. Details are in [`docs/file-api.md`](docs/file-api.md).
