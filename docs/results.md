# Smoke-test results

Host: RTX 3090 compute GPU, GTX 1080 display GPU.
Checkpoint: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`.
Prompt: `A ceramic mug on a wooden desk, steam rising, morning light through a window, photorealistic`.

| Date | Size | Frames | FPS | Offload | Seconds | Result |
|---|---|---|---|---|---|---|
| 2026-12-30 | 832x480 | 81 | 16 | no, full GPU | failed after ~8 min | VAE decode ran out of GPU memory on the 24 GiB card |
| 2026-12-30 | 832x480 | 81 | 16 | model CPU offload + VAE tiling | 510.41 | 5.06 s H.264 clip, steam rising from the mug |
| 2026-12-30 | 832x480 | 81 | 16 | installed GTK Generate | 506.53 | Same prompt from `/usr/bin/marvinos-video`; clip shown in the window |

The product default is model CPU offload with VAE tiling.

## MagCache

Same prompt, size, and seed 0, run from the installed `marvinos-video`
command. SSIM and PSNR compare each clip with the 510.41 s baseline.

| Speed | Max skip | Threshold | Skipped steps | Seconds | Speedup | SSIM | PSNR |
|---|---|---|---|---|---|---|---|
| `full` | 0 | n/a | 0 of 50 | 510.41 | 1.00x | n/a | n/a |
| `balanced` | 2 | 0.06 | 22 of 50 | 306.05 | 1.67x | 0.988 | 42.9 dB |
| `fast` | 4 | 0.12 | 28 of 50 | 253.89 | 2.01x | 0.985 | 40.2 dB |

This is one mostly static scene. Busier scenes will usually differ more.

The ratios were measured at 832x480 with 81 frames and the checkpoint's
`flow_shift` of 3.0. A second prompt and a smaller 480x288 clip gave nearly
the same curve. With `flow_shift` 5.0, which the original MagCache code
defaults to, the curve is flatter, so the same threshold skips more steps
there. Here a 0.06 threshold skips 22 steps at either skip limit, which is
why `fast` uses 0.12.
