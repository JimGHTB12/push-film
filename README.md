# PUSH

<img src="thumbnail.png" width="100%" alt="PUSH: 86.5 km obsidian slab splitting with golden fractures above the glowing domino chain and planetary cloud deck">

A `71.73 s` (`1920x1080`, `30 fps`, `2,152` frames) ray-traced short film with a synthesized soundtrack, written and rendered from scratch by **Claude Opus 5.5** (`xhigh`, via Claude Code / T3 Code) on an unshared Google Colab G4 (**NVIDIA RTX PRO 6000 Blackwell**, 96 GB VRAM).

**Watch:** [`push_share.mp4`](push_share.mp4) (`80.1 MiB`, 9.2 Mbps 1080p30 H.264 + AAC) · **Proof & logs:** [`proof/`](proof/) · **Contact sheet:** [`contact_sheet.jpg`](contact_sheet.jpg) · **Agent notes:** [`NOTES.md`](NOTES.md) · **Provenance:** [`generation.json`](generation.json)

## Premise

A world trapped in permanent night. A ladybug pushes over a `1.20 cm` domino her own size. Each domino topples one `1.5x` bigger — `38` dominoes arranged along a logarithmic spiral from `1.20 cm` up to `39.31 km`, passing through moss, garden, village, city, mountains, bioluminescent sea, and cloud deck — until the final giant strikes the `86.49 km` double-blank slab blocking the sun (`7,207,743x` continuous scale span across a `97.20 km` radius). Night was only its shadow. Her push runs back up the chain as light, splits the slab from foot to crown, and brings it down into a rolling wall of clouds; sunrise breaks and the camera dives back through every scale to the ladybug flying across the sun.

## Gallery

| | | |
|---|---|---|
| <img src="stills/01_ladybug_push.png" width="260" alt="Macro shot of the ladybug bracing against the 1.2 cm first domino"> | <img src="stills/02_garden_chain.png" width="260" alt="Wooden dominoes with glowing gold pips toppling among tulips and mushrooms"> | <img src="stills/03_city_monoliths.png" width="260" alt="City-scale brick dominoes with lit zigzag staircases over glowing streets and sky jellyfish"> |
| <img src="stills/04_mountain_giants.png" width="260" alt="Mountain-scale rock monolith dominoes illuminating the valley below"> | <img src="stills/05_bioluminescent_coast.png" width="260" alt="Coastal monoliths above bioluminescent water and drifting sky jellyfish"> | <img src="stills/06_cloud_swoop.png" width="260" alt="Side-on camera swoop through the cloud layer as colossal dominoes fall under stars"> |
| <img src="stills/07_second_push_pulse.png" width="260" alt="Golden pulse racing up the entire domino chain toward the 86.5 km slab"> | <img src="stills/08_slab_splits.png" width="260" alt="Molten golden cracks splitting the 86.5 km obsidian slab from bottom to top"> | <img src="stills/09_sunrise_burst.png" width="260" alt="Gold sunrise breaking directly above the cracking, falling slab"> |
| <img src="stills/10_cloud_shockwave.png" width="260" alt="Rolling wall of golden cloud expanding beneath the falling slab"> | <img src="stills/11_morning_village_dive.png" width="260" alt="Morning return dive over a waking timbered village beneath the toppled domino chain"> | <img src="stills/12_ladybug_flight.png" width="260" alt="Golden morning meadow as the ladybug lifts off across the sun"> |

## Built From Scratch (Zero 3D Frameworks)

All code was written by Opus 5.5 in a single delegated session (`14 h 17 min` active across 4 runs; no Blender, Three.js, Unreal, or video frameworks):

| Component | Location | Details |
|---|---|---|
| Path tracer | [`src/`](src/) | Custom C++/CUDA/OptiX renderer (`9` files, `377` lines): `dev.cu`, `rt.cpp`, procedural domino/material/media shaders (`domino.h`, `mats.h`, `media.h`) |
| Scene & pipeline | [`py/`](py/) | `39` Python modules (`1,701` lines): self-similar log-spiral terrain (`145.72M` unique triangles), world population (`151.82M` unique / `1.083B` instanced triangles, `33,729` static lamps, `576,598` objects), ladybug rig & clipping meter (`bug.py`, `clip.py`), camera & clock (`cam.py`, `clock.py`), grading & encoding (`post.py`, `encode.py`) |
| Neural denoiser | [`py/dn.py`](py/dn.py), [`cache/dn.pt`](cache/dn.pt) | Trained for `60,000` steps on `530` noisy/clean render pairs from this film itself (`5.72 MiB` weights included) |
| Sound | [`py/sound.py`](py/sound.py) | Fully synthesized soundtrack retimed to events: footsteps, impacts, low strings, drums, slab fracture crackle, and cloud shockwave air (`-13.9 LUFS`, `LRA 9.5 LU`, `-1.6 dBFS` true peak) |

## Verification & Proof (`proof/`)

Every claim about geometry, scale span, path tracing, neural denoising, and procedural audio can be verified directly in [`proof/`](proof/) and the source files:

- **Scale span (`7,207,743x` / `1.20 cm` to `86.49 km`):** Defined in [`py/chain.py`](py/chain.py) (`H0 = 0.012`, `RS = 1.5`, `N = 38`, `HW = 2.2`) and verified verbatim in [`proof/diagnostics.txt`](proof/diagnostics.txt) (`h[0] = 0.012 m`, `h[37] = 39,314.96 m`, `h[38] = 86,492.91 m`, radial span `1.89 cm` to `97.20 km`).
- **Triangle, object & light counts:** Raw verbatim render logs in [`proof/logs/master0.log`](proof/logs/master0.log) and [`proof/logs/master1.log`](proof/logs/master1.log) record `151,823,980` unique triangles (`145.72M` terrain + `6.11M` procedural assets), `1,082,788,768` instanced triangles (`7.00 GB` GPU BVH), `33,729` static lamps, and `498,923` scatter instances (`576,598` objects expanding the `3,107` 26-tree groves).
- **Custom denoiser training:** [`proof/logs/dn60.log`](proof/logs/dn60.log) records all `60,000` training steps (`val MSE 0.00425` vs. `0.01269` noisy input) for [`cache/dn.pt`](cache/dn.pt). [`proof/denoiser_training_pair.jpg`](proof/denoiser_training_pair.jpg) shows a side-by-side raw noisy low-SPP OptiX path-traced frame and its high-SPP target pulled directly from `cache/dn/*.npz`.
- **Iterative render evolution:** [`proof/evolution.jpg`](proof/evolution.jpg) shows four real stages across the 14-hour session: noisy early `workprint1.mp4` -> mid-build `workprint2.mp4` -> first `119.5 s` cut -> final `71.7 s` cut.
- **Procedural audio & sync:** [`proof/sound_spectrogram.png`](proof/sound_spectrogram.png) plots the synthesized `fx`, `music`, `ambience`, and `master` stems with all `38` strike-onset markers; [`proof/diagnostics.txt`](proof/diagnostics.txt) includes verbatim `py/chk.py` (`<= 3 ms` onset error), `py/sync.py` (`median 8 ms`, `33/38` within `40 ms`), and `py/clip.py` outputs.
- **Cryptographic manifest:** [`proof/SHA256SUMS.txt`](proof/SHA256SUMS.txt) lists SHA-256 hashes for the `148.3 MB` master `film.mp4`, in-repo `push_share.mp4`, `cache/dn.pt`, and every source file.

| Path tracer noise vs. target (`cache/dn/*.npz`) | Session progression (`workprint1` -> final cut) |
|---|---|
| <img src="proof/denoiser_training_pair.jpg" width="420" alt="Side-by-side raw low-SPP Monte Carlo OptiX noise vs high-SPP reference target"> | <img src="proof/evolution.jpg" width="420" alt="Four-stage build progression from noisy Workprint 1 to final 71.7s cut"> |

<img src="proof/sound_spectrogram.png" width="850" alt="Synthesized audio stem levels, spectrogram, and 38 domino strike onset markers">

## Technical Specs

- **Resolution & frame rate:** `1920x1080`, `30 fps`, `2,152` frames (`71.73 s`), `H.264 High` (`yuv420p`, `bt709`)
- **Audio:** `AAC-LC` stereo `48 kHz` (`320 kbps` master / `192 kbps` share), `-13.9 LUFS`, `LRA 9.5 LU`, true peak `-1.6 dBFS`
- **Integrity:** `0` decode errors across all `2,152` frames; `0` opening ladybug-domino clipping frames (`py/clip.py 32 184 1`); `<= 3 ms` synthesized audio onset error; `median 8 ms` picture-sound sync (`33/38` within `40 ms`, remaining 5 verified frame-by-frame)
- **Build runs (`14 h 17 min` active):** Run 1 (`10 h 07 min`, initial engine + 119.5 s cut) -> Run 2 (`37 min`, opening ladybug contact fix) -> Run 3 (`2 h 08 min`, lit opening, side-on space swoop, splitting slab climax, gold sunrise burst, cloud shockwave dive, regrade, expanded score: 107.1 s) -> Run 4 (`1 h 25 min`, social-retention pacing cut to 71.73 s with background life preserved at natural speed)

## Rebuilding From Source

Requires Linux with an NVIDIA RTX GPU (OptiX-capable), CUDA toolkit (`nvcc`), `g++`, Python 3.12+ (`torch`, `numpy`, `scipy`, `numba`, `Pillow`), and `ffmpeg`.

```bash
git clone --depth 1 https://github.com/NVIDIA/optix-dev third_party/optix-dev
ln -s "$PWD" /content/megascale-world
bash src/build.sh                 # compiles librt.so + dev.optixir
python3 py/master.py              # renders 2,152 denoised HDR frames (use SHARD=0/1 NSH=2 for parallel shards)
python3 py/sound.py               # synthesizes out/sound.wav
python3 py/encode.py film.mp4     # grades, applies grain/fade, encodes H.264 + AAC
```

## Excluded Large / Proprietary Files

Listed in [`generation.json`](generation.json) (`not_in_repo`):
- `film.mp4` (`148.3 MB` CRF-18 master, exceeds GitHub's `100 MB` file limit; `push_share.mp4` is included in-repo at `80.1 MiB` / `9.2 Mbps`)
- `third_party/optix-dev/` (NVIDIA proprietary OptiX SDK headers — clone upstream before building)
- `dev.optixir`, `librt.so` (rebuilt by `src/build.sh`)
- `frames/` (HDR `.npy` frame cache), `cache/dn/` (`~6.8 GB` denoiser training pairs), and intermediate workprints
