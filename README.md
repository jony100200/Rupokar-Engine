<p align="center">
  <img src="Assets/rupokar-banner.jpg" alt="Rupokar — Create more. Upgrade less." width="100%">
</p>

# Rupokar

**Create more. Upgrade less.** Local image and video inference for consumer hardware, from Kalponic Studio.

Rupokar is an inference engine, not a graphical editor. Run it directly, integrate its local job API, or connect it to ComfyUI. Keep your models, reference files and generated media on your own machine.

[Download v0.1.0 preview](https://github.com/jony100200/Rupokar-Engine/releases/tag/v0.1.0) · [Quick start](docs/GETTING_STARTED.md) · [Model downloads](docs/MODEL_DOWNLOADS.md) · [Features](FEATURES.md) · [Prompting guide](docs/IMAGE_PROMPTING_GUIDE.md) · [Roadmap](ROADMAP.md) · [Release notes](RELEASE_NOTES.md)

## What it creates

<table>
<tr>
<td width="50%"><img src="Assets/showcase/anima-q6.webp" alt="Anima illustration"><br><b>Anima Base — illustration</b></td>
<td width="50%"><img src="Assets/showcase/z-image-w4a8.webp" alt="Z-Image architectural photograph"><br><b>Z-Image Turbo — photography</b></td>
</tr>
<tr>
<td><img src="Assets/showcase/krea2-q5.webp" alt="Krea 2 portrait"><br><b>Krea 2 Turbo — art direction</b></td>
<td><img src="Assets/showcase/h3-image-q5.webp" alt="MiniMax H3 watchmaker workshop"><br><b>MiniMax H3 Image — cinematic stills</b></td>
</tr>
</table>

### Native audiovisual video — 15-second continuous clip

https://github.com/user-attachments/assets/6e641665-64e7-4c45-ae90-4ac0194fc96b

15.42 seconds, 512 × 288, with synchronized audio and first/last-frame continuation. [Download original MP4](https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0/rupokar-15s-cinematic.mp4).

### Short audiovisual sample

https://github.com/user-attachments/assets/8038e475-6658-4f11-81d7-a086cc1edc75

Play the original generated clip above and unmute to hear its synchronized audio. [Showcase player](https://github.com/jony100200/Rupokar-Engine/issues/1) · [Original MP4](Assets/showcase/h3-video-demo.mp4)

### 4 GB NVIDIA laptop proof (RTX 3050 Laptop 4 GB)

[![Play 4 GB RTX 3050 Laptop talking video](https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0-preview2/rtx3050-4gb-video-frames-vs-b60.png)](https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0-preview2/Choloman-Laptop3050-4GB-4step-124f-seed77.mp4)

![RTX 3050 4 GB CUDA parity sheet vs desktop RTX 4060 Ti](https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0-preview2/rtx3050-4gb-cuda-parity-sheet.png)

[Watch/download 4 GB laptop talking video (MP4)](https://github.com/jony100200/Rupokar-Engine/releases/download/v0.1.0-preview2/Choloman-Laptop3050-4GB-4step-124f-seed77.mp4) · [Preview 2 release notes](https://github.com/jony100200/Rupokar-Engine/releases/tag/v0.1.0-preview2)

The images and video are actual Rupokar qualification outputs, resized or repackaged for display. The brand banner is promotional artwork, not a benchmark result.

## Why Rupokar?

- Local image generation and audiovisual video with configurable memory budgets.
- Native Intel Arc OpenCL video engine, Vulkan/CUDA image backends, and model-specific recipes.
- Reuse compatible models already on your computer; no mandatory cloud account.
- Native BF16 video LoRA stacking, first/last-frame conditioning and MP4 with synchronized audio.
- Local HTTP job API, ComfyUI starter workflows and automatic idle engine unloading.

## Quick start — Windows

1. Download the portable ZIP from [Releases](https://github.com/jony100200/Rupokar-Engine/releases/tag/v0.1.0) and extract it to a writable folder.
2. Install your GPU driver and the [Windows runtime prerequisites](docs/WINDOWS_REQUIREMENTS.md). FFmpeg is required for video; CUDA image mode requires the CUDA 13 cuBLAS runtime. No Python or ComfyUI installation is needed for standalone generation.
3. Download the exact Anima Q6 model, encoder and VAE in the [model guide](docs/MODEL_DOWNLOADS.md). Put them in the local model folders, or point `rupokar.toml` to your existing library.
4. Open PowerShell in the extracted folder and run:

```powershell
.\rupokar.exe doctor
.\rupokar.exe run anima-q6k --budget-gb 4 --seed 42 -p "masterpiece, best quality, safe, a fox baker carrying bread in a sunlit stone village" -o fox.png
```

Your result is written to the configured output directory. See [Getting started](docs/GETTING_STARTED.md) for video, custom paths and troubleshooting.

## Models and hardware

| Model | Task | Preview scope |
|---|---|---|
| Anima Q6_K | Illustration | Download guide; qualified image recipe |
| Z-Image Turbo W4A8 | Photography | Download guide; qualified image recipe |
| Krea 2 Turbo Q5 | Image generation | Download guide; qualified image recipe |
| MiniMax H3 Image Ojon Q5 | Image generation | Download guide; B60 Vulkan tested at 18 GB configured budget |
| MiniMax H3 INT4 + DMAD | Audiovisual video | Download guide; native Intel Arc OpenCL |
| FLUX.2 Klein Base 4B | Image creation / editing | Existing exact local checkpoint required; public KS/Ojon weight downloads pending |
| Choloman | Character-reference video | Existing local checkpoint required; public download pending |

On a physical **4 GB RTX 3050 Laptop**, Anima, Z-Image Turbo W4A8, and FLUX.2 Klein 4B run natively on CUDA, and 5-second MiniMax H3 talking video with audio runs through OpenCL (about 25 min on the 4 GB laptop; about 3–4 min on Intel Arc Pro B60). Headless laptop GPUs automatically keep a 0.3 GB VRAM margin (`RUPOKAR_VRAM_MARGIN_GB` overrides). Native CUDA video is planned for a future update. Linux source is provided; portable binary releases target Windows x86-64.

## Measured native video example

| Configuration | Result |
|---|---:|
| Resolution / duration | 512 × 288 / 5.17 s, 124 frames at 24 fps |
| Adapter stack | DMAD + cinematic BF16 LoRA |
| Configured budget | 4 GiB, Intel Arc Pro B60 |
| OS process dedicated GPU peak | 2.02 GiB |
| OS process shared GPU peak | 0.52 GiB |
| End-to-end render | 197.91 s |

Measurements are from one specific qualification run; they are not cross-device performance guarantees. See [Features](FEATURES.md) for details.

## Integration and support

- [ComfyUI setup](integrations/comfyui/README.md)
- [Source and backend details](engine/README.md)
- [Report an issue](https://github.com/jony100200/Rupokar-Engine/issues/new/choose) — include the version, GPU, driver, recipe and reproducible command. Remove private file paths or credentials from logs.

**Rupokar · Kalponic Studio**
