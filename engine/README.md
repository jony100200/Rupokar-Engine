# Engine

stable-diffusion.cpp at the commit in `pin.toml`, with the patches in `patches/` applied in order. Release builds use the portable CPU baseline in `pin.toml` (AVX2, `GGML_NATIVE=OFF`); a native build on an AVX-512 machine stops at start on CPUs without it.

## Carried changes

Each was measured before and after on the same model, seed and settings.

| Patch | What it changes | Measured |
| --- | --- | --- |
| 0001 step-cache fallback | A cache reuse that fails runs the full step instead of counting as skipped | Output identical before and after (Anima, EasyCache) |
| 0002 OS free-VRAM planning | Plans with the driver's free-memory reading when it is lower than the CUDA runtime's | 50.2 s to 20.0 s per image with 11 GB held by another process; identical output; no change on an idle card |
| 0003 ComfyUI NVFP4 loading | Loads NVFP4 safetensors | Before: internal error. After: Krea 2 Turbo NVFP4 renders at 12.6 s per image |
| 0004 Z-Image F16 attention scaling | Scales the attention output projection for half-precision weights as well as quantized ones | Before: Z-Image Turbo Q5 GGUF renders a blank white image. After: a correct image at 5.6 s. Other models unchanged |
| 0005 mapped pages handed back | With `--mmap`, weights copied to the card from the mapped file leave the process's resident memory; they stay in the OS file cache | Krea 2 Turbo Q5, 6 GB VRAM budget: peak working set 13.0 GB (run stopped, free RAM under 3 GB) to 1.4 GB; same image |
| 0006 mapped weights in the RAM plan | With `--mmap` the planner charges RAM only for weights that cannot be mapped, and keeps the pages of weights streamed on every step resident while RAM allows | Krea 2 Turbo Q5, 6 GB VRAM budget, 9.4 GB RAM free: 112.0 s (stock) and 145.3 s (0005 alone) to 58.5 s per image; same image |
| 0007 `--max-ram` | A RAM budget the caller passes, like `--max-vram`; kept pages are handed back when free RAM falls under what the caller left free | Same run: free RAM fell to 2.6 GB with the engine's own budget, never under 3.3 GB with `--max-ram` |
| 0008 Vulkan pinned host tensors | Binds pinned host buffers (graph-cut segment outputs when weights stream from RAM) directly instead of reading them as device buffers | RTX 3050 Laptop 4 GB, Vulkan, Klein 4B Q5: before, crash (0xC0000005 in `ggml_vk_add`); after, two images, 83.5 s warm. CUDA unaffected |

## Not carried from the earlier fork

| Change | Why |
| --- | --- |
| Krea 2 reference boost (`ref_boost`, conditioning rebalance) | It was never in the fork's source: the old patch was dropped in the August resync and not rewritten. Nothing to measure, so nothing to carry. It needs a fresh patch on upstream's `krea2_edit` preset and an edit test with reference images. |
| SageAttention kernel | Upstream ships its own (`--sage-attn`). On Anima at 768 px it made no difference (18.7 s against 18.4 s). |
| ComfyUI W4A4 / W4A8 loaders | Upstream loads both and keeps the weights packed. |
| Qwen Image 2.1 model code | Upstream has its own implementation. |
| Server LoRA-folder workaround | Fixed upstream. |
| Free-VRAM planner tier ladder (RAM, NVMe, LAN tiers) | Unused by the engine. Only the free-memory check was kept, as patch 0002. |

## trellis2.c (image to GLB, no Python)

Pinned in `pin.toml` under `[trellis2-c]`. Two builds: CUDA and Vulkan. Run the Vulkan one on the Intel Arc Pro B60 with `--backend vulkan --device 2`. A SYCL backend would need the sparse kernels ported, so it is not built.

Weight layout (one folder, passed to `--model`, `--dino`, `--birefnet`):

| Folder | Contents |
| --- | --- |
| `TRELLIS.2-4B/` | `ckpts/*.safetensors` (bf16 flows, decoders), `pipeline.json` |
| `dinov3-vitl16-pretrain-lvd1689m/` | `model.safetensors` |
| `BiRefNet/` | `BiRefNet-F16.gguf` |

Run with `--no-model-cache`: it keeps one model on the card at a time. Default caching keeps every model resident.

Measured on the stock `T.png`, 512 profile, textured, 1M-face target, `--no-model-cache`:

| Card | Seconds | Peak VRAM | Peak working set |
| --- | --- | --- | --- |
| RTX 4060 Ti, CUDA | 152 to 175 | 6.3 GB | 1.5 GB |
| Arc Pro B60, Vulkan | 303 | 4.3 GB | 1.5 GB |

The two outputs agree to 0.98 silhouette IoU. Without `--no-model-cache` the RTX peaks at 14.4 GB VRAM.

### trellis2.c patches (`patches/trellis2-c/`, applied in order on the pin)

| Patch | What it changes | Measured |
| --- | --- | --- |
| 0002 BTC3D tile conditioning | `--btc3d` and `--btc3d-*` flags on `trellis2-image-to-gltf`, `pixal3d-image-to-gltf` and `trellis2-texture-mesh`; off by default | Not yet measured end-to-end; applies after 0001 |
| 0003 Pixal3D NAF direct conv fallback | Direct convolution fallback when `im2col` workspace exceeds available GPU memory | Prevents OOM on lower-VRAM cards |

BTC3D (Li et al., arXiv 2609.39709, no code released), as built from the paper:

- The prepared condition image is cut into N x N overlapping tiles. Each tile goes through the same DINOv3 encoder at the native condition resolution (the image is prepared at `T + (N-1)*stride` pixels, so a tile is never resampled twice).
- Tile weight = mean foreground alpha of the tile, normalized; tiles sorted heaviest first (paper Eq. 3-4).
- Per flow step, with the paper's time `tp = 1 - t` (TRELLIS runs noise 1 to data 0): `lambda = clip(beta*tp - beta + 1, 0, 1)`, gates `g_k = sigmoid(beta*(lambda - (k-1)/(K-1)))`, `w_k(t) = g_k w_k / sum`, condition `(1 - alpha) * global + alpha * sum_k w_k(t) tile_k` (Eq. 5-8). Defaults N=3, alpha=0.4, beta=2, the paper's best ablation.
- Applied in the texture flow, as the paper says. Pixal3D's texture flow takes only the 5 global DINO tokens (CLS and registers; its patch features are projected onto voxels), so there BTC3D blends those 5 tokens.

Designed beyond the paper (it leaves these open): 25 % tile overlap (`--btc3d-overlap`); the special tokens blend like the others; `--btc3d-schedule ramp|paper-ramp` scales alpha by lambda so tiles have no influence in the high-noise steps (the paper keeps alpha constant and only shifts the tile mix); `--btc3d-map spatial` gives each global patch token the tile features sampled at its own image position (bilinear, feathered over overlaps) instead of the paper's index-aligned tensor blend; `--btc3d-stages shape|all` also applies it to the final shape flow, which then runs cond and uncond as two batch-1 passes.

Evaluation plan: Arc Pro B60 Vulkan, `--no-model-cache`, fixed seed across representative test assets comparing base, `--btc3d`, and `--btc3d --btc3d-map spatial --btc3d-schedule ramp` on silhouette IoU, color/albedo error, detail ratio, runtime, and per-process VRAM. Enable by default only if measured to win.
## Music engine (audio.cpp)

audio.cpp at the `[audio-cpp]` commit in `pin.toml`, with `patches/audiocpp/` applied in order. Built with only the `ace_step` model family and `GGML_MAX_NAME=128` (ComfyUI's ACE-Step GGUF has 67-character tensor names).

| Patch | What it changes | Measured |
| --- | --- | --- |
| 0001 optional base DiT | The ACE-Step package spec no longer requires the base DiT | Before: a turbo-only package stops on the missing `acestep-v15-base` files. After: it loads and runs |
| 0002 other tools' file layouts | A model spec's tensor source may carry regex rename rules; shapes that differ only in size-1 dimensions match | ComfyUI's ACE-Step files (Q6_K DiT GGUF, Qwen text encoders, Oobleck VAE) are read in place: no converted copy on disk |
| 0003 Vulkan VAE decode | No col2im transposed conv on Vulkan | Arc B60, 60 s of music. Before: ggml aborts (work-group count over the device limit). After: decoded in 5.4 s |
| 0004 peak under full scale | The decoded clip is scaled down as a whole when its peak is over -0.2 dBFS, before the PCM16 WAV writer clamps it | 60 s lo-fi before: 6141 clipped samples. After: three 105 s renders with decoded peaks of 0.99-1.10, 0 clipped samples |
