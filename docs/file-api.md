# File API video generator

This package can generate one local video. File API does not call it yet.
The generator does not listen on a LAN or TCP port.

## Install paths

| Path | Purpose |
|---|---|
| `/opt/marvinos-video` | Package root |
| `/opt/marvinos-video/src` | Python package sources |
| `/opt/marvinos-video/.venv` | Private Diffusers / PyTorch environment |
| `/opt/marvinos-video/models/wan2.1-t2v-1.3b` | Wan 2.1 T2V 1.3B weights |
| `/usr/bin/marvinos-video` | Desktop launcher and non-interactive command |
| `/usr/bin/marvinos-video-fetch-model` | Fetch the product weights if they are missing |
| `/usr/share/applications/com.marvinos.Video.desktop` | Desktop launcher |
| `/usr/share/icons/hicolor/512x512/apps/marvinos-video.png` | Desktop icon |

The Debian archive cannot hold the multi-gigabyte checkpoint in one member.
Package install runs the fetch helper when the weights are absent.

## Readiness check

```bash
/usr/bin/marvinos-video ready
```

The command writes one JSON object on stdout. Exit status is 0 when `ok` is true.
`speeds` lists the accepted `--speed` values and `default_speed` names the default.

## Non-interactive generate command

```bash
/usr/bin/marvinos-video generate \
  --prompt "A ceramic mug on a wooden desk, steam rising, morning light" \
  --width 832 --height 480 --frames 81 --fps 16 --seed 0
```

On success the command writes one JSON object on stdout. `output_path` is an
absolute path the calling user can read. Installed runs write under
`~/.cache/marvinos-video/outputs/`.

`--speed` accepts `full`, `balanced`, or `fast`. The default is `balanced`.
`balanced` and `fast` skip some denoising steps with MagCache. The result
reports `speed`, `steps`, and `skipped_steps`.

## GPU lease

Every generation, from the window or from `generate`, holds the shared
File API GPU lease on `/run/marvinos/file-api.sock` (`GET`/`POST /gpu/session`).

- Acquire with owner `marvinos-video`, reason `generate video`, `ttl_sec` 120.
- Refresh every 20 seconds. If the lease expires and the GPU is free, take it
  again. If another app took it, stop at the next denoising step.
- Move the model off the GPU, then release the lease. Release also happens on
  errors, Ctrl-C, `SIGTERM`, and when the window closes.
- If any app holds the lease, or deep thinking has parked the GPU, generation
  is refused with a non-zero exit and a message on stderr. The window grays
  out Generate and names the holder.
- If File API is installed but cannot be reached, generation is refused. On a
  host without File API, generation runs without a lease.
- `ready` reports whether the generator is installed. It ignores the lease.

A caller that already holds the lease, such as File API running this job
inside `generator_gpu.hold()`, passes that lease in `MARVINOS_GPU_LEASE`.
The generator keeps it refreshed and leaves its release to the caller.
Without that variable the generator sees the caller's lease and refuses.

The lease keeps other GPU work from starting. It does not unload resident
Ollama models, because File API has no route that lets an app do that.
