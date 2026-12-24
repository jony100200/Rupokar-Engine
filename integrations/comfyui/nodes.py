"""Rupokar HTTP backend nodes for ComfyUI.

Runs zero PyTorch video weights inside ComfyUI (ComfyUI can even run with `--cpu`
at 0 MB VRAM on Intel Arc or 4-6 GB cards) and delegates generation to a local
`rupokar serve` instance via the `rupokar.job/1` contract.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import torch
from PIL import Image

try:
    import comfy.model_management as _comfy_mm
except Exception:  # pragma: no cover - outside ComfyUI runtime
    _comfy_mm = None


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Rupokar server HTTP {err.code} on {url}: {body}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"Could not reach Rupokar server at {url} (start `rupokar serve` first): {err}") from err


def _tensor_to_png_data_uri(image: torch.Tensor) -> str:
    arr = image[0].detach().cpu().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
    buf = io.BytesIO()
    Image.fromarray(arr[:, :, :3], mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_mp4_to_tensors(mp4_path: str, width: int, height: int, sample_rate: int = 32000) -> tuple[torch.Tensor, dict[str, Any]]:
    raw_rgb = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", mp4_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stderr=subprocess.PIPE,
    )
    frame_bytes = width * height * 3
    if frame_bytes == 0 or len(raw_rgb) < frame_bytes:
        raise RuntimeError(f"Decoded MP4 {mp4_path} produced no video frames")
    n_frames = len(raw_rgb) // frame_bytes
    rgb = np.frombuffer(raw_rgb[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, height, width, 3)
    images = torch.from_numpy(rgb.astype(np.float32) / 255.0)

    raw_pcm = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", mp4_path, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(sample_rate), "-"],
        stderr=subprocess.PIPE,
    )
    if len(raw_pcm) >= 8:
        pcm = np.frombuffer(raw_pcm, dtype=np.float32).reshape(-1, 2).T.copy()
        waveform = torch.from_numpy(pcm).unsqueeze(0)
    else:
        waveform = torch.zeros((1, 2, sample_rate), dtype=torch.float32)
    return images, {"waveform": waveform, "sample_rate": sample_rate}


class RupokarVideoGenerate:
    """Generate synchronized video + 32 kHz stereo audio via a local `rupokar serve` host."""

    CATEGORY = "Rupokar"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("images", "audio", "mp4_path")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "server_url": ("STRING", {"default": "http://127.0.0.1:1234"}),
                "recipe": (
                    [
                        "auto",
                        "minimax-h3-fl2va-int4-4step-sol24",
                        "minimax-h3-fl2va-int4-sol24",
                        "choloman-h3-fitq-200l-sol24",
                        "choloman-h3-w4a8-sol24",
                    ],
                ),
                "task": (["t2v", "i2v", "ref2v", "flf2v"],),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 512, "min": 256, "max": 1280, "step": 32}),
                "height": ("INT", {"default": 288, "min": 256, "max": 1280, "step": 32}),
                "frames": ("INT", {"default": 124, "min": 5, "max": 192, "step": 17}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 32}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0x7FFFFFFF}),
                "teacache": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "sparse_attn": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 20.0, "step": 0.5}),
            },
            "optional": {
                "ref_image": ("IMAGE",),
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "lora_name": ("STRING", {"default": ""}),
                "lora_strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "lora_2_name": ("STRING", {"default": ""}),
                "lora_2_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "beta57_2step": ("BOOLEAN", {"default": False}),
            },
        }

    def generate(
        self,
        server_url: str,
        recipe: str,
        task: str,
        prompt: str,
        width: int,
        height: int,
        frames: int,
        steps: int,
        seed: int,
        teacache: float,
        sparse_attn: float = 5.0,
        ref_image: torch.Tensor | None = None,
        first_frame: torch.Tensor | None = None,
        last_frame: torch.Tensor | None = None,
        lora_name: str = "",
        lora_strength: float = 0.7,
        lora_2_name: str = "",
        lora_2_strength: float = 1.0,
        beta57_2step: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any], str]:
        base = server_url.rstrip("/")
        model_pick: dict[str, Any] = {"role": "video"} if recipe == "auto" else {"recipe": recipe}
        params: dict[str, Any] = {
            "prompt": prompt,
            "width": int(width),
            "height": int(height),
            "frames": int(frames),
            "fps": 24,
            "steps": int(steps),
            "seed": int(seed),
        }
        if beta57_2step:
            params["beta57_2step"] = True
            params["steps"] = 2
            params.pop("teacache", None)
        elif teacache > 0.0:
            params["teacache"] = round(float(teacache), 4)
        if sparse_attn > 0.0:
            params["sparse_attn"] = round(float(sparse_attn), 3)
        if ref_image is not None:
            params["ref_image"] = _tensor_to_png_data_uri(ref_image)
        if first_frame is not None:
            params["first_frame"] = _tensor_to_png_data_uri(first_frame)
        if last_frame is not None:
            params["last_frame"] = _tensor_to_png_data_uri(last_frame)
        loras: list[dict[str, Any]] = []
        if lora_name.strip():
            loras.append({"path": lora_name.strip(), "strength": float(lora_strength)})
        if lora_2_name.strip():
            loras.append({"path": lora_2_name.strip(), "strength": float(lora_2_strength)})
        if loras:
            params["lora"] = loras

        submitted = _http_json(
            f"{base}/rupokar/v1/jobs",
            {"contract": "rupokar.job/1", "mode": "vid_gen", "task": task, "model": model_pick, "params": params},
        )
        job_id = submitted["id"]
        while True:
            if _comfy_mm is not None and _comfy_mm.processing_interrupted():
                try:
                    _http_json(f"{base}/rupokar/v1/jobs/{job_id}/cancel", {})
                except Exception:
                    pass
                _comfy_mm.throw_exception_if_processing_interrupted()
            state = _http_json(f"{base}/rupokar/v1/jobs/{job_id}")
            status = state.get("status")
            if status == "completed":
                outputs = state.get("result", {}).get("outputs", [])
                if not outputs or "b64_json" not in outputs[0]:
                    raise RuntimeError(f"Rupokar job {job_id} returned no video payload")
                mp4_bytes = base64.b64decode(outputs[0]["b64_json"])
                out_dir = os.path.join(tempfile.gettempdir(), "rupokar_comfyui")
                os.makedirs(out_dir, exist_ok=True)
                mp4_path = os.path.join(out_dir, f"rupokar_{job_id}.mp4")
                with open(mp4_path, "wb") as f:
                    f.write(mp4_bytes)
                out_w = int(outputs[0].get("width", width))
                out_h = int(outputs[0].get("height", height))
                images, audio = _decode_mp4_to_tensors(mp4_path, out_w, out_h)
                return (images, audio, mp4_path)
            if status in ("failed", "cancelled"):
                err = state.get("error", {})
                raise RuntimeError(f"Rupokar job {job_id} {status}: {err.get('message', state)}")
            time.sleep(0.5)


class RupokarImageGenerate:
    """Generate or edit images via a local `rupokar serve` host (`sd-server`, zero ComfyUI VRAM)."""

    CATEGORY = "Rupokar"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "png_path")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "server_url": ("STRING", {"default": "http://127.0.0.1:1234"}),
                "recipe": (
                    [
                        "auto",
                        "zimage-turbo-w4a8",
                        "zimage-turbo-q5",
                        "anima-q6k",
                        "flux2-klein-4b-q5",
                        "krea2-turbo-q5",
                        "minimax-h3-image-molmo-q5",
                    ],
                ),
                "task": (["txt2img", "img2img", "edit"],),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32}),
                "height": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 32}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 64}),
                "cfg_scale": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 20.0, "step": 0.1}),
                "sampler": (["euler", "euler_a", "dpm++2m", "heun", "lcm"], {"default": "euler"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0x7FFFFFFF}),
            },
            "optional": {
                "init_image": ("IMAGE",),
                "lora_name": ("STRING", {"default": ""}),
                "lora_strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    def generate(
        self,
        server_url: str,
        recipe: str,
        task: str,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        sampler: str,
        seed: int,
        init_image: torch.Tensor | None = None,
        lora_name: str = "",
        lora_strength: float = 0.8,
    ) -> tuple[torch.Tensor, str]:
        base = server_url.rstrip("/")
        model_pick: dict[str, Any] = {"role": "draft"} if recipe == "auto" else {"recipe": recipe}
        params: dict[str, Any] = {
            "prompt": prompt,
            "width": int(width),
            "height": int(height),
            "seed": int(seed),
            "output_format": "png",
            "sample_params": {
                "sample_method": sampler,
                "sample_steps": int(steps),
                "guidance": {"txt_cfg": float(cfg_scale)},
            },
        }
        if negative_prompt.strip():
            params["negative_prompt"] = negative_prompt.strip()
        if init_image is not None:
            uri = _tensor_to_png_data_uri(init_image)
            b64 = uri.split(";base64,", 1)[1]
            if task == "edit":
                params["ref_images"] = [b64]
            else:
                params["init_image"] = b64
        if lora_name.strip():
            params["lora"] = [{"path": lora_name.strip(), "multiplier": float(lora_strength)}]

        submitted = _http_json(
            f"{base}/rupokar/v1/jobs",
            {"contract": "rupokar.job/1", "mode": "img_gen", "task": task, "model": model_pick, "params": params},
        )
        job_id = submitted["id"]
        while True:
            if _comfy_mm is not None and _comfy_mm.processing_interrupted():
                try:
                    _http_json(f"{base}/rupokar/v1/jobs/{job_id}/cancel", {})
                except Exception:
                    pass
                _comfy_mm.throw_exception_if_processing_interrupted()
            state = _http_json(f"{base}/rupokar/v1/jobs/{job_id}")
            status = state.get("status")
            if status == "completed":
                outputs = state.get("result", {}).get("outputs", [])
                if not outputs or "b64_json" not in outputs[0]:
                    raise RuntimeError(f"Rupokar image job {job_id} returned no image payload")
                png_bytes = base64.b64decode(outputs[0]["b64_json"])
                out_dir = os.path.join(tempfile.gettempdir(), "rupokar_comfyui")
                os.makedirs(out_dir, exist_ok=True)
                png_path = os.path.join(out_dir, f"rupokar_{job_id}.png")
                with open(png_path, "wb") as f:
                    f.write(png_bytes)
                img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                arr = np.asarray(img, dtype=np.float32) / 255.0
                return (torch.from_numpy(arr).unsqueeze(0), png_path)
            if status in ("failed", "cancelled"):
                err = state.get("error", {})
                raise RuntimeError(f"Rupokar image job {job_id} {status}: {err.get('message', state)}")
            time.sleep(0.5)


class RupokarLastFrame:
    """Extract the final frame of a video batch for seamless `flf2v` shot chaining."""

    CATEGORY = "Rupokar"
    FUNCTION = "last_frame"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("frame",)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {"required": {"images": ("IMAGE",)}}

    def last_frame(self, images: torch.Tensor) -> tuple[torch.Tensor]:
        return (images[-1:].clone(),)


NODE_CLASS_MAPPINGS = {
    "RupokarImageGenerate": RupokarImageGenerate,
    "RupokarVideoGenerate": RupokarVideoGenerate,
    "RupokarLastFrame": RupokarLastFrame,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RupokarImageGenerate": "Rupokar Image Generate (Native 4GB)",
    "RupokarVideoGenerate": "Rupokar Video Generate (Native 4GB)",
    "RupokarLastFrame": "Rupokar Extract Last Frame",
}
