# Getting started with Rupokar

## 1. Install

Extract the release to a writable folder. Use the executable shipped for your platform, with working GPU drivers, and install ffmpeg on PATH for video. The portable package includes configured engine binaries and adjacent libraries; system runtimes and drivers are still required. Do not copy old executables over a new release. Preserve your models/output separately.

## 2. Models

See [Model downloads](MODEL_DOWNLOADS.md). Download only the files needed by your selected recipe. By default, the extracted release uses the following local layout:

```text
rupokar/
  rupokar.exe
  rupokar.toml
  engine/
  recipes/
  models/       # download model files here, following the model guide
  output/       # generated files
  input/        # optional; create this folder for your reference files
```

No files from a developer's computer are required. You can keep your existing ComfyUI model library on your own drive and point Rupokar to it without duplicating your models. Edit only the top-level settings in the supplied `rupokar.toml`; keep its engine/server sections intact:

```toml
models = ["models", "E:/MyAI/ComfyUI/models"]
recipes = "recipes"
output = "E:/MyAI/RupokarOutputs"
```

The example drive and folder names are placeholders; replace them with your own locations. Use forward slashes in TOML paths on Windows, or absolute Linux paths on Linux. Relative configuration paths are resolved from the configuration file, not the terminal's current folder. You can also use `--models "E:/MyAI/ComfyUI/models"` and `--output-dir "E:/MyAI/RupokarOutputs"` for a single invocation; model-folder overrides replace the configured list. Input images and prompt files are referenced by their own local paths. Quote paths containing spaces. Do not change the encoder or VAE independently unless the recipe calls for it.

## 3. Check your machine

```powershell
.\rupokar.exe --version
.\rupokar.exe doctor
.\rupokar.exe config
```

Run commands from the extracted folder. On Linux use ./rupokar. Resolve missing model files, runtime or GPU errors before generating. Close unnecessary GPU-heavy applications. A configured 4 GB budget is not a promise of compatibility on every GPU.

Rupokar keeps 1.5 GB of the card free for the desktop. A card with no monitor attached, such as a laptop's NVIDIA card while the integrated GPU drives the screen, keeps 0.3 GB; `doctor` shows which. Set `RUPOKAR_VRAM_MARGIN_GB` to choose the margin yourself.

## 4. First image

```powershell
.\rupokar.exe run anima-q6k --budget-gb 4 --seed 42 -p "masterpiece, best quality, safe, a fox baker carrying bread, warm hand-painted animation background" -o fox.png
```

Use the [image prompting guide](IMAGE_PROMPTING_GUIDE.md) for the curated image families. FLUX editing is available with the existing qualified KS Q5 checkpoint on NVIDIA; the exact public checkpoint download is pending. Only use this example if you already have that checkpoint and its matching components. Pass your own local source image after the separator:

```powershell
.\rupokar.exe run flux2-klein-4b-q5 --budget-gb 6 -p "Change the sky to twilight; preserve the buildings and camera angle." -o edited.png -- -r "input/my photo.png"
```

## 5. First talking video (Intel Arc or NVIDIA, OpenCL)

Create the optional input folder and save a short, simple scene description as input/prompt.txt. Use the native host launcher instead of calling internal engine commands.

```powershell
.\rupokar.exe run minimax-h3-fl2va-int4-4step-sol24 --budget-gb 4 --teacache 0.15 --sparse-attn 5.0 -p "@input/prompt.txt" -o clip.mp4
```

The default recipe is a short clip; long films should be built from shots. On NVIDIA the clip runs through the OpenCL engine with the measured settings for the card; a 4 GB RTX 3050 Laptop takes about 25 minutes for it. The CUDA video path is not qualified yet. Runtime LoRA adapters must match the base checkpoint; unsupported dtypes or shapes are rejected.

## 6. ComfyUI and local server

Copy integrations/comfyui to ComfyUI/custom_nodes/ComfyUI-Rupokar. Restart ComfyUI. Launch Rupokar:

```powershell
.\rupokar.exe serve --listen 127.0.0.1 --port 1234 --budget-gb 4 --idle-minutes 2
```

The server releases its idle engine after two minutes with no work and reloads it on the next job. This is also the default. Active jobs are not cancelled by the idle timer. One-shot CLI jobs release their process resources when they exit.

Load the talking-video or first/last-frame starter workflow from integrations/comfyui/workflows. The character-reference workflow requires the existing local Choloman checkpoint, which is not yet publicly downloadable. Keep the server on localhost unless you have a trusted network setup. Use --cpu for ComfyUI if only its interface and non-GPU operations are needed; external enhancement nodes may require GPU memory. The server endpoints include /rupokar/v1/status, /rupokar/v1/catalog and /rupokar/v1/jobs.

## 7. If a job fails

- Missing file: check the exact recipe's filenames and model roots with doctor/config.
- Insufficient resources: close other workloads, use the supported smaller recipe or reduce resolution using documented workflow controls. Avoid overriding safety limits.
- Unsupported GPU or adapter: select a qualified backend/model; do not assume a similarly named checkpoint works.
- Missing MP4: confirm ffmpeg is available and the output folder is writable.
- Blank image or unusable audio: keep the prompt, seed, recipe, backend and log; retry the known baseline before changing model components.
- After a batch: save outputs and unload unused models. Do not terminate another active job.

## 8. Updating, rollback, and download recovery

- **Side-by-side updates:** Extract each new release ZIP into a fresh versioned folder (for example, `rupokar-0.1.1`) beside your existing folder. Keep the new release's bundled `rupokar.toml` and engine/server paths. Copy only your own model roots, LoRA roots and output setting from the old configuration, or provide them on the command line. Never overwrite an earlier working installation in place.
- **Rollback:** Keep the previous extracted folder intact until the new release passes `rupokar doctor` and a test render. Rolling back is switching back to the prior folder; model files and outputs remain untouched.
- **Broken or truncated downloads:** Compare downloaded model files against the SHA-256 checksums in [Model downloads](MODEL_DOWNLOADS.md) (`Get-FileHash <file> -Algorithm SHA256` on Windows or `sha256sum <file>` on Linux). Delete and re-download any mismatched or zero-byte file; if a release ZIP fails extraction or checksum verification, remove the partial archive and download a clean copy before extracting.

When reporting a reproducible problem, include version, operating system, GPU, driver, exact recipe, command and error; exclude personal paths and secrets. Never overwrite the previous working installation when testing a new build.
