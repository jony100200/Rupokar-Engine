# ComfyUI-Rupokar

Connect ComfyUI to your local Rupokar server. The video nodes use the native audiovisual engine rather than loading a PyTorch video checkpoint inside ComfyUI. The native video preview is qualified on Intel Arc OpenCL; NVIDIA native video is not yet qualified.

## Setup

1. Copy this folder into your own `ComfyUI/custom_nodes/ComfyUI-Rupokar`.
2. Install the model files using the Rupokar release's [model download guide](../../docs/MODEL_DOWNLOADS.md) before copying this integration, and set your local model roots in `rupokar.toml`.
3. From your extracted Rupokar folder, start the server:
   ```powershell
   .\rupokar.exe serve --listen 127.0.0.1 --port 1234 --budget-gb 4 --idle-minutes 2
   ```
4. Restart ComfyUI and import a workflow from the installed integration's `workflows/` folder.

The default server endpoint is on your own computer. The server unloads idle engine resources after two minutes and reloads on demand. ComfyUI can run with `--cpu` when only its interface and CPU operations are needed; external enhancement nodes may require their own GPU memory.

## Starter workflows

- `t2v_talking_4gb.json`: text-to-video with audio, using the four-step H3 recipe.
- `flf2v_chainer_4gb.json`: first/last-frame continuation for assembling shots.
- `ref2v_character_4gb.json`: advanced local-weight-only workflow; requires the existing Choloman reference-video checkpoint (public download pending).

The 4 GiB native video budget was qualified on an Intel Arc Pro B60, not on every physical 4 GB GPU. Use your own local images and prompts. Outputs are returned to ComfyUI; save them with the workflow's local output nodes. No developer-side input, output or model directory is needed.
