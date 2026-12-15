# Features and hardware support

Rupokar is a local generation engine with a command line and local job server. Models are downloaded separately. An SSD and 16 GB RAM are the recommended starting point; larger models may require substantially more RAM or VRAM.

| Feature | Current preview scope |
|---|---|
| Image generation | Anima, Z-Image Turbo, FLUX.2 Klein Base 4B, Krea 2 Turbo, MiniMax H3 Image; individual recipe/backend evidence differs |
| Photo editing | FLUX.2 Klein Base 4B, demonstrated with existing KS Q5 and Ojon Q4 weights; exact public downloads pending |
| Audiovisual video | MiniMax H3 native OpenCL; text, image and first/last-frame conditioning; character reference requires existing local Choloman weights |
| LoRA | BF16 native video adapters; two stacked adapters generated a complete clip in a configured 4 GiB budget |
| Output | MP4 with synchronized audio; PNG images |
| Resource selection | Live hardware discovery, explicit budget, recipe selection, preflight and bounded native allocation |
| Integration | Local job API, catalog and initial ComfyUI video nodes/workflows |
| Music and 3D | Optional preview integrations; require separate compatible backend/model installation and qualification |

## Hardware

| Tier | Practical scope |
|---|---|
| 4 GB | Selected small image recipes; 512×288 talking video tested with a 4 GiB limit on an Intel Arc Pro B60 |
| 6 GB | Additional room for supported image editing and streaming |
| 8 GB | Additional working memory for selected recipes; not a universal model guarantee |
| Higher-memory | H3 Image and demanding image/video settings; consult recipe and current machine availability |

The native video proof used a 24 GB Intel GPU constrained to a 4 GiB admitted budget. The measured engine-owned DiT peak was about 1.75 GiB, not whole-device driver memory. A full cinematic test on a physical 4 GB laptop is still pending. Native NVIDIA audiovisual support remains unqualified; image recipes use supported Vulkan/CUDA backends where measured.

A 5.17-second, 124-frame Intel video proof rendered in 186.2 seconds using the S181 four-step DMAD recipe with cache and sparse-attention acceleration. Actual times depend on GPU, SSD, model, prompt and other workloads. Multi-shot films are assembled from clips.

## Workflow

- Select a recipe, run the hardware/model check, generate, and inspect the output.
- Keep the model loaded for a contiguous batch where supported. The server unloads idle engine resources after two minutes by default; CLI jobs release resources on exit.
- Use ComfyUI for workflow assembly, optional refinements and export; external enhancement tools are not bundled as guaranteed core features.
- Use the model-specific [prompting guide](docs/IMAGE_PROMPTING_GUIDE.md) for good starting prompts.

See [Getting started](docs/GETTING_STARTED.md) and [Model downloads](docs/MODEL_DOWNLOADS.md).
