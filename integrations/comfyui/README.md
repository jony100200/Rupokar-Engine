# ComfyUI-Rupokar

Connect ComfyUI to your local Rupokar server. ComfyUI loads zero diffusion weights and can run with `--cpu`.

## Setup

1. Copy this folder into `ComfyUI/custom_nodes/ComfyUI-Rupokar`.
2. Download the model files listed in [Model downloads](../../docs/MODEL_DOWNLOADS.md) and set your model paths in `rupokar.toml`.
3. Start Rupokar from your extracted release folder:
   ```powershell
   .\rupokar.exe serve --listen 127.0.0.1 --port 1234 --budget-gb 4 --idle-minutes 2
   ```
4. Restart ComfyUI and load a starter workflow from `workflows/`.

The server unloads idle engine memory after two minutes and reloads automatically on the next job.

## Starter workflows

- `t2i_image_4gb.json`: `768×768` image generation via `RupokarImageGenerate` (`zimage-turbo-w4a8`, `steps=8`, `cfg_scale=1.0`).
- `t2v_talking_4gb.json`: 5 s (`124 f`) text-to-video with audio (`steps=4`, `teacache=0.0`, `sparse_attn=5.0`).
- `flf2v_chainer_4gb.json`: first/last-frame continuation for multi-shot clips (`steps=4`, `teacache=0.0`, `sparse_attn=5.0`).
- `ref2v_character_4gb.json`: character-reference video using local Choloman (চলমান) weights (public download pending).

## LoRA stacking & 2-step video

- `minimax-h3-fl2va-int4-4step-sol24` attaches its 4-step DMAD LoRA automatically. Use `lora_name` / `lora_strength` (and optional `lora_2_name` / `lora_2_strength`) to stack style or cinematic LoRAs without editing server config.
- Enable `beta57_2step` for fast 2-step H3 generation (`steps` is set to `2` and `teacache` is skipped).
- On NVIDIA 4 GB laptops, talking video runs through OpenCL; native CUDA video is planned for a future update.
