# License survey for local video generation

MarvinOS already draws a hard line for shipped model weights:

- commercially permissible only
- Apache 2.0 or equivalent
- no Qwen Research / non-commercial weights
- no CC-BY-NC weights
- no revenue-capped community licenses

This note records the checkpoint used by the first Debian package.
Model cards and license files were checked on 2026-12-30. This is an
engineering filter, not legal advice.

## Product checkpoint

| Piece | Source | License |
|---|---|---|
| Transformer, scheduler, tokenizer | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | Apache 2.0 |
| Text encoder | umt5-xxl, bundled in that repo | Apache 2.0 |
| VAE | Wan VAE, bundled in that repo | Apache 2.0 |
| License text | `Wan-AI/Wan2.1-T2V-1.3B` `LICENSE.txt` | Apache 2.0 |
| Diffusers / Transformers | Hugging Face | Apache 2.0 |
| PyTorch | PyTorch | BSD-style |

Wan 2.1 T2V 1.3B is the first ship candidate because every required weight
in the Diffusers repo is Apache 2.0. Later Wan 2.2 checkpoints are also
Apache 2.0, and they can be added after a hardware trial.

## MagCache acceleration

MagCache (Ma et al., "MagCache: Fast Video Generation with Magnitude-Aware
Cache", arXiv:2506.09045) is a training-free method. It adds no weights.

| Piece | Source | License |
|---|---|---|
| Implementation | `diffusers/hooks/mag_cache.py`, unmodified, inside the bundled Diffusers | Apache 2.0 |
| Magnitude ratios | `src/marvinos_video/magcache/`, measured here with `scripts/calibrate_magcache.py` | AGPLv3, with the rest of this package |
| Skip limits and threshold | Settings published in sections 4.1 and 4.3 of the paper | Published settings |

The package installs the Diffusers license at
`/usr/share/doc/marvinos-video/LICENSE.diffusers`.

Nothing is copied from the `Zehong-Ma/MagCache` repository, including its
code and its ratio tables. Its `LICENSE` file is a copy of the VideoSys
license and carries CC BY-NC 4.0 terms for other components. The FLUX ratio
table inside Diffusers is never used, because every run passes the ratios
measured here.

## Not used here

HunyuanVideo, MiniMax H3, LTX-2.x, Kandinsky 5/6, Ovi audio, Open-Sora 2.0,
SkyReels, and Stable Video Diffusion stay off this package. Their headline
cards either use a community license or bundle a VAE / audio decoder that
does.
