# Model downloads

Models are separate from Rupokar. Download each required file from its upstream publisher, place it under the relative path shown below inside a model folder listed in `rupokar.toml`, and run `rupokar doctor` (or `GET /rupokar/v1/catalog`) to verify discovery.

All links below point to pinned Hugging Face revisions whose files were verified byte-for-byte against our local SHA-256 checksums unless explicitly marked as pending public upload or community alternative. Do not rename arbitrary weights to satisfy a recipe.

## Curated image models

### Anima Base v1.0 (`anima-q6k`) — all components SHA-256 verified

| Role | Target path | Pinned source | SHA-256 |
|---|---|---|---|
| Diffusion model | `unet/anima-base-v1.0-Q6_K.gguf` | [Abiray/Anima-base-v1.0-GGUF](https://huggingface.co/Abiray/Anima-base-v1.0-GGUF/blob/23bc46e07aa5/anima-base-v1.0-Q6_K.gguf) | `712fa483e7b61688d7a6957780633d48cd98b7890fc8a92bfb8e42507667ae16` |
| Text encoder | `text_encoders/Anima/qwen_3_06b_base.safetensors` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f4399/split_files/text_encoders/qwen_3_06b_base.safetensors) | `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba` |
| VAE | `vae/qwen_image_vae.safetensors` | [circlestone-labs/Anima](https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f4399/split_files/vae/qwen_image_vae.safetensors) | `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f` |

### Z-Image Turbo (`zimage-turbo-w4a8`) — all components SHA-256 verified

| Role | Target path | Pinned source | SHA-256 |
|---|---|---|---|
| Diffusion model | `diffusion_models/z_image_turbo_w4a8.safetensors` | [CuTIsolation/Z-Image-Turbo-W4A8](https://huggingface.co/CuTIsolation/Z-Image-Turbo-W4A8/blob/2213223dca1a/z_image_turbo_w4a8.safetensors) | `e5f510fb97c871337121617f0c85827399887d5d6c22da8931a04c32785677cd` |
| Text encoder | `text_encoders/Zimage/qwen_3_4b_w4a8.safetensors` | [CuTIsolation/Z-Image-Turbo-W4A8](https://huggingface.co/CuTIsolation/Z-Image-Turbo-W4A8/blob/2213223dca1a/qwen_3_4b_w4a8.safetensors) | `953a3a40dd7ab0d17150174325e106f7b7484a89e01acd14260d6dd9d84247f2` |
| VAE | `vae/ae_FLUX_VAE.safetensors` (or `vae/ae.safetensors`) | [Comfy-Org/z_image_turbo](https://huggingface.co/Comfy-Org/z_image_turbo/blob/6fc90a3b1b65/split_files/vae/ae.safetensors) | `afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38` |

### Krea 2 Turbo (`krea2-turbo-q5` / `krea2-turbo-nvfp4`) — all components SHA-256 verified

| Role | Target path | Pinned source | SHA-256 |
|---|---|---|---|
| Diffusion model (Q5) | `unet/Krea-2-Turbo-Q5_K_M.gguf` | [Abiray/Krea-2-Turbo-GGUF](https://huggingface.co/Abiray/Krea-2-Turbo-GGUF/blob/ac1417a9e773/Krea-2-Turbo-Q5_K_M.gguf) | `b099686bffa5d190e78ade000f753000b7953c7ee582087a738322a22377933d` |
| Diffusion model (NVFP4, CUDA only) | `diffusion_models/Flux/krea2_turbo_nvfp4.safetensors` | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2/blob/588feaf955b0/diffusion_models/krea2_turbo_nvfp4.safetensors) | `61527003b2d537055494d01bc8efe51d6e86e64192ba23e3721a5647231fe394` |
| Text encoder | `clip/Qwen3VL-4B-Instruct-abliterated-Q8_0.gguf` | [mradermacher/Qwen3-VL-4B-Instruct-abliterated-GGUF](https://huggingface.co/mradermacher/Qwen3-VL-4B-Instruct-abliterated-GGUF/blob/7fee02c320e4/Qwen3-VL-4B-Instruct-abliterated.Q8_0.gguf) (save under recipe filename) | `d44ac0fada32ca23dfa7a657614331797f5ec97d58386c9c1712ca442db6cfdf` |
| VAE | `vae/wanvideo/Wan2_1_VAE_bf16.safetensors` | [Kijai/WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy/blob/8260d429d19f/Wan2_1_VAE_bf16.safetensors) | `1ab9a32cc2c740f6e39d80d367ce5dcc28db8c71b79b28670546b8973e9d75f9` |

### MiniMax H3 Image (`minimax-h3-image-molmo-q5`) — all components SHA-256 verified

| Role | Target path | Pinned source | SHA-256 |
|---|---|---|---|
| Diffusion model | `diffusion_models/MiniMax-H3-Image-Ojon-Q5.gguf` | [KalponicStudio/MiniMax-H3-Image-Ojon](https://huggingface.co/KalponicStudio/MiniMax-H3-Image-Ojon/blob/02cab08289c6/MiniMax-H3-Image-Ojon-Q5.gguf) | `30c1c28924759aea6a3910405f47c31b404e1cf39cd2b70a037bcece4f9d0b35` |
| Text encoder | `text_encoders/Molmo2-8B-H3Encoder-Ojon-Q6_K.gguf` | [KalponicStudio/Molmo2-8B-H3Encoder-Ojon](https://huggingface.co/KalponicStudio/Molmo2-8B-H3Encoder-Ojon/blob/122ed388a1d2/Molmo2-8B-H3Encoder-Ojon-Q6_K.gguf) | `90d3a6a7cb37aa86e9d66dc3473e5565f9650f6069aff15dd4bd22f60d85ec82` |
| VAE | `vae/minimax_h3_image_vae_fp16.safetensors` | [Comfy-Org/MiniMax-H3-Image](https://huggingface.co/Comfy-Org/MiniMax-H3-Image/blob/bacff39403ac/vae/minimax_h3_image_vae_fp16.safetensors) | `d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af` |

### FLUX.2 Klein Base 4B (`flux2-klein-4b-q5`) — encoder & VAE SHA-256 verified; DiT public artifact note

| Role | Target path | Pinned source | SHA-256 |
|---|---|---|---|
| Diffusion model | `unet/flux-2-klein-base-4b-Q5_K-ks.gguf` (exact tested file; public download pending) | Original: [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B). Obtainable community GGUFs: [unsloth/FLUX.2-klein-base-4B-GGUF](https://huggingface.co/unsloth/FLUX.2-klein-base-4B-GGUF/tree/2ea5cccd7d42) (`Q5_K_M` SHA-256 `1252620f38658466...`; `Q4_K_M` SHA-256 `5e3893a005ec1b05...`). Local KS Q5 (`0a2e8d82...`) and Ojon Q4 (`82d75e1a...`) public upload pending. Community alternatives are not the exact tested files and are not qualified replacements; do not rename them to bypass model discovery. | See note |
| Text encoder | `text_encoders/Qwen3-4B-Q4_K_M.gguf` | [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/bc640142c66e/Qwen3-4B-Q4_K_M.gguf) | `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` |
| VAE | `vae/flux2-vae.safetensors` | [Comfy-Org/flux2-klein](https://huggingface.co/Comfy-Org/flux2-klein/blob/5b3abca5c0dc/split_files/vae/flux2-vae.safetensors) | `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3` |

## MiniMax H3 talking video: four-step recipe (`minimax-h3-fl2va-int4-4step-sol24`) — all 6 components SHA-256 verified

| Role | Target path | Pinned source | SHA-256 |
|---|---|---|---|
| Diffusion model | `diffusion_models/minimax-h3-fl2va-int4.safetensors` | [sfumato-ai/MiniMax-H3-INT4](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/7b3aca37f1a8/dit/minimax-h3-fl2va-int4.safetensors) | `2ac9f51e2aa70aa4e2808fd0c8d3f8d45965a5b5bf2e2242728fb0bccee47153` |
| 4-step DMAD LoRA | `loras/h3/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors` | [Kijai/MiniMax-H3-experimental](https://huggingface.co/Kijai/MiniMax-H3-experimental/blob/43680538b2fc/loras/minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors) | `ddfdd94f4c9a0f32bf3649bb8e98ca20db572e4db6bcd9cca546a5b33ea32d11` |
| Text encoder | `text_encoders/Molmo2-8B-H3Encoder-Ojon-Q6_K.gguf` | [KalponicStudio/Molmo2-8B-H3Encoder-Ojon](https://huggingface.co/KalponicStudio/Molmo2-8B-H3Encoder-Ojon/blob/122ed388a1d2/Molmo2-8B-H3Encoder-Ojon-Q6_K.gguf) | `90d3a6a7cb37aa86e9d66dc3473e5565f9650f6069aff15dd4bd22f60d85ec82` |
| Tokenizer | `text_encoders/Molmo2-8B-Minimax-H3/tokenizer.json` | [allenai/Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B/blob/e28fa28597e5/tokenizer.json) | `95e80901c901584f416b8fd4349fd60022774b89ba4377626511f0562cc599f7` |
| Video VAE | `vae/MiniMax-H3/minimax_h3_sol_vae_int8_convrot.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/4b53a3519143/vae/minimax_h3_sol_vae_int8_convrot.safetensors) | `a742069ba173bc3aba64cf8d8289d073e0818f2753f2fc2768f0342645089682` |
| Audio VAE | `vae/MiniMax/minimax_h3_audio_vae_fp32.safetensors` | [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/4b53a3519143/vae/minimax_h3_audio_vae_fp32.safetensors) | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |

The 8-step turbo profile uses the same base, encoder, tokenizer, and VAEs with `loras/Minimax h3/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` (upstream 8-step LoRA available in [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/4b53a3519143/loras)). The custom Choloman (চলমান) FITQ/Ref2V checkpoint is not yet a public download.

## File placement

Follow the bundled `models-manifest.toml` for suggested folder names and each recipe's `[files]` patterns for required components. A diffusion model is not standalone: the matching text encoder, VAE, and any required LoRA or tokenizer must also be present.

See each model publisher's page for applicable license terms.
