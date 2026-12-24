# Rupokar v0.1.0 Preview 2 — 4 GB NVIDIA laptops, faster caching and ComfyUI image node

A major milestone for affordable consumer hardware: **people with a 4 GB graphics card can now generate both images and talking video with audio locally.**

## 4 GB NVIDIA Laptop Showcase (RTX 3050 Laptop 4 GB)

### Talking video with audio (5.17 s, 512×288, 124 f — OpenCL)

[![Play 4 GB RTX 3050 Laptop talking video](https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0-preview2/rtx3050-4gb-video-frames-vs-b60.png)](https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0-preview2/Choloman-Laptop3050-4GB-4step-124f-seed77.mp4)

https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0-preview2/Choloman-Laptop3050-4GB-4step-124f-seed77.mp4

> Click the preview above (or the link) to play/download `Choloman-Laptop3050-4GB-4step-124f-seed77.mp4` (AAC audio, 4-step DMAD, `~25 min`, `1.8 GB` VRAM rise on `3.4 GB` cap).

### CUDA 768×768 image parity vs. desktop RTX 4060 Ti

![RTX 3050 4 GB CUDA parity sheet vs desktop RTX 4060 Ti](https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0-preview2/rtx3050-4gb-cuda-parity-sheet.png)

| Model / Task | Backend | Warm Time (4 GB Laptop) | Peak VRAM | Notes |
|---|---|---:|---:|---|
| Z-Image Turbo W4A8 (`768×768`) | **CUDA** | **20.6 s** | 2.49 GB | SSIM 0.986–0.995 vs. desktop |
| Anima Q6_K (`768×768`) | **CUDA** | **49.3 s** | 2.02 GB | SSIM 0.991–0.995 vs. desktop |
| FLUX.2 Klein 4B Q5 (`768×768`) | **CUDA** | **56.7 s** | 3.25 GB | SSIM 0.975–0.984 vs. desktop |
| MiniMax H3 talking video (`512×288`, 5.17 s + audio) | **OpenCL** | **~25 min** | 1.8 GB | Same recipe as Arc Pro B60 demo |

## What's achieved in Preview 2

- **Smart VRAM margin for laptops:** Headless discrete GPUs (no display attached) automatically keep **0.3 GB** free instead of 1.5 GB, expanding usable VRAM on a 4 GB laptop from `2.2 GB` to **`3.4 GB`**. Override anytime with `RUPOKAR_VRAM_MARGIN_GB`.
- **Faster OpenCL H3 video caching:**
  - Passes the full admitted VRAM cap to `phase_memory::device_phase` (no longer artificially halved on 6 GB / 8 GB+ GPUs).
  - Uses a `512 MiB` OpenCL staging reserve when `lat_h/lat_w <= 32` (matching CUDA), freeing **`+512 MiB` for resident DiT weights** on 4 GB `512×288` clips (`615.7 → 1,127.7 MiB` cache).
  - Caps default layer prefetch to 1/3 of the host cache (max `640 MiB`) so tight-RAM PCs keep more slabs resident instead of re-reading weights from disk/LAN.
  - Includes improved FP32 dense accumulation and local-memory tiling on Intel Arc GPUs.
- **Portable builds & stability:** AVX2 CPU baseline (works without AVX-512), CUDA arch `86` and `89` support, and Vulkan pinned-host-tensor fix (`0008`).
- **ComfyUI integration (`integrations/comfyui/`):** New `RupokarImageGenerate` node (`t2i_image_4gb.json`), dual-LoRA stacking on video, and fast 2-step `beta57_2step` H3 sampling — zero diffusion weights loaded in ComfyUI.
- **Streamlined docs:** Added [ROADMAP.md](ROADMAP.md) and [RELEASE_NOTES.md](RELEASE_NOTES.md), shipped automatically in release ZIPs via `src/pack.rs`.

## Roadmap updates

- **Achieved:** Physical 4 GB NVIDIA laptop CUDA images and OpenCL talking video, portable AVX2/CUDA builds, smart headless VRAM margin, ComfyUI image + dual-LoRA + 2-step H3 nodes, and improved OpenCL caching.
- **Next:** Native CUDA video path (faster NVIDIA video without OpenCL fallback), public downloads for remaining curated editing/character-reference checkpoints, and optional low-VRAM 3D/audio runtimes.

## How to update / downloads

- **Source & ComfyUI integration:** Available in this tag (`v0.1.0-preview2`). Copy `integrations/comfyui` into `ComfyUI/custom_nodes/ComfyUI-Rupokar` and restart ComfyUI.
- **Compiled Windows portable ZIP:** Preview 2 is a **source + showcase pre-release** (no rebuilt Preview 2 binary ZIP is attached yet). Existing Windows users can continue using the portable ZIP from [v0.1.0](https://github.com/jony100200/Rupokar-Engine/releases/tag/v0.1.0) until the rebuilt Preview 2 ZIP is uploaded; always extract new ZIPs into a fresh folder beside your existing install and keep your `models`, `loras`, and `output` paths separate.

## Known limits

- NVIDIA talking video currently runs through OpenCL; native CUDA video is planned next.
- Public downloads for FLUX.2 Klein KS Q5 and Choloman FITQ checkpoints are still pending; see [Model downloads](docs/MODEL_DOWNLOADS.md) for verified public alternatives.
