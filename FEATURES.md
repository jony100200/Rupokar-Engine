# Features and hardware support

Rupokar is a local image and video generation engine with a CLI and local HTTP job server (`127.0.0.1`). Models are downloaded separately. An SSD and 16 GB RAM are recommended; larger models benefit from additional RAM or VRAM.

| Feature | What you get |
|---|---|
| Image generation | Anima, Z-Image Turbo, FLUX.2 Klein Base 4B, Krea 2 Turbo, and MiniMax H3 Image |
| Image editing | Source-image editing via FLUX.2 Klein Base 4B (local Q5/Q4 weights) |
| Audiovisual video | MiniMax H3 text-to-video, image-to-video, and first/last-frame video with synchronized audio |
| Fast video sampling | 4-step DMAD and 2-step Beta57 options with optional dual-LoRA stacking |
| Outputs | PNG images and MP4 video with synchronized audio |
| Automatic sizing | Hardware discovery, explicit memory budget, desktop vs. headless VRAM margin, and idle unload |
| ComfyUI nodes | `RupokarImageGenerate`, `RupokarVideoGenerate`, and `RupokarLastFrame` (`--cpu` ComfyUI compatible) |

## Hardware tiers

| Tier | What runs well |
|---|---|
| **4 GB** | Z-Image Turbo W4A8, Anima Q6_K, FLUX.2 Klein 4B Q5 (CUDA on NVIDIA; OpenCL on Intel Arc). 512×288 5-second talking video runs via OpenCL on Intel Arc and NVIDIA 4 GB laptops |
| **6 GB** | Extra headroom for image editing and faster streaming |
| **8 GB** | Comfort zone for higher-resolution image recipes and smoother video streaming |
| **16 GB+** | H3 Image and heavier image/video settings with more resident layers |

A headless card (such as a laptop's discrete NVIDIA GPU behind an integrated display adapter) automatically keeps a 0.3 GB margin instead of 1.5 GB; override anytime with `RUPOKAR_VRAM_MARGIN_GB`.

CUDA native video support is not included yet (NVIDIA video runs through OpenCL). Optional local-only Choloman character-reference weights are not yet publicly hosted.

See [Getting started](docs/GETTING_STARTED.md) and [Model downloads](docs/MODEL_DOWNLOADS.md).
