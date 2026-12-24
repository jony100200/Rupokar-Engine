# Rupokar Release Notes — v0.1.0 Preview 2

A portable update focused on 4 GB laptops, ComfyUI workflows, and faster video generation.

## What's new

- **4 GB NVIDIA laptop support:** Run Anima, Z-Image Turbo W4A8, and FLUX.2 Klein 4B on CUDA, and 5-second MiniMax H3 talking video through OpenCL.
- **Smart VRAM margin:** Headless GPUs (such as laptop discrete GPUs behind integrated graphics) automatically keep 0.3 GB free instead of 1.5 GB. Override with `RUPOKAR_VRAM_MARGIN_GB`.
- **Portable CPU & GPU builds:** Built with an AVX2 CPU baseline (runs on CPUs without AVX-512) and CUDA arch 86/89 support, plus a Vulkan pinned-tensor stability fix.
- **ComfyUI image & video upgrades:** New `RupokarImageGenerate` node (`txt2img`, `img2img`, `edit`), dual-LoRA stacking on video, and fast 2-step `beta57_2step` H3 sampling.
- **Faster OpenCL H3 video caching:** Passes the full admitted VRAM budget to the phase cache planner, uses a 512 MiB OpenCL staging reserve for `lat_h/lat_w <= 32` (`+512 MiB` resident DiT cache on 4 GB `512×288` clips), and caps default layer prefetch to 1/3 of the host cache so tight-RAM PCs keep more slabs resident. Includes improved FP32 dense accumulation and local-memory tiling on Intel Arc GPUs.
- **Updated guides:** Streamlined [Getting started](docs/GETTING_STARTED.md), [Model downloads](docs/MODEL_DOWNLOADS.md), and [Image prompting guide](docs/IMAGE_PROMPTING_GUIDE.md).

## How to update

1. Extract the new compiled release ZIP into a **fresh folder** beside your existing installation.
2. Copy only your `models`, `loras`, and `output` paths into the new `rupokar.toml` (keep the new engine and server sections as shipped).
3. Run `rupokar doctor` to confirm your GPU and model files.
4. Keep your previous folder until your first render succeeds.

## Known limits

- NVIDIA talking video uses OpenCL; native CUDA video is planned for a future update.
- Public downloads for the local FLUX.2 Klein KS Q5 and Choloman FITQ checkpoints are still pending; see [Model downloads](docs/MODEL_DOWNLOADS.md) for available alternatives.
