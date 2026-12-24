# Changelog

## v0.1.0 Preview 2

- **4 GB NVIDIA laptop support:** CUDA images (`Anima`, `Z-Image Turbo W4A8`, `FLUX.2 Klein 4B`) and OpenCL talking video (`MiniMax H3`, 5 s with audio) on physical 4 GB laptop hardware.
- **Smart VRAM & cache management:** Automatic 0.3 GB margin on headless GPUs (`RUPOKAR_VRAM_MARGIN_GB` overrides), full admitted VRAM cap passed to the phase cache planner, 512 MiB OpenCL staging for `lat_h/lat_w <= 32` (`+512 MiB` resident DiT cache on 4 GB `512×288` clips), and proportional layer prefetch (1/3 of host cache, max 640 MiB).
- **Portable builds & stability:** AVX2 CPU baseline (runs without AVX-512), CUDA arch 86/89 support, and Vulkan pinned-host-tensor fix.
- **ComfyUI integration:** New `RupokarImageGenerate` node (`t2i_image_4gb.json`), dual-LoRA stacking, and 2-step `beta57_2step` H3 sampling.
- **Streamlined docs:** Added [ROADMAP.md](ROADMAP.md) and [RELEASE_NOTES.md](RELEASE_NOTES.md), shipped in release ZIPs.

## v0.1.0 — Public preview

Initial Windows x86-64 portable preview of Rupokar, with local image inference, native Intel OpenCL audiovisual video, LoRA stacking, first/last-frame workflows, local job API and ComfyUI integration.

- Curated image recipes and exact model-download guidance.
- Portable configuration with user-selected local model and output paths.
- Native video memory admission defaults, two-adapter support and improved error messages.
- Idle model unloading by default; model and runtime checks; side-by-side installation guidance.
- Scoped preview: native NVIDIA video and physical 4 GB cinematic qualification are not established. FLUX KS/Ojon and Choloman exact public checkpoint downloads are pending.

Models are downloaded separately. See [Getting started](docs/GETTING_STARTED.md) and [Features](FEATURES.md).
