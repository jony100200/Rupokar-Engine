# Windows runtime requirements (v0.1.0)

The portable x86-64 ZIP contains the Rupokar host, native Rust video engine, and compiled CUDA/Vulkan image engines. No compiling, Rust toolchain, C++ compiler, CMake, Python, PyTorch, ComfyUI, custom PowerShell scripts, Setu, or Probaho is required for standalone use.

## Required on the user's computer

| Component | When needed |
|---|---|
| Windows 10/11 x64 and compatible GPU driver | All modes; tested on Windows x64 |
| Microsoft Visual C++ v14 x64 Redistributable | All executable modes; install the [Microsoft runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist/) if missing |
| Vulkan loader (`vulkan-1.dll`) and working Vulkan driver | Vulkan image mode and the bundled CUDA CLI (which also imports this loader) |
| NVIDIA CUDA 13-compatible driver and cuBLAS 13 runtime (`cublas64_13.dll`, `cublasLt64_13.dll`) | CUDA image mode only; use the [CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive/) or appropriate NVIDIA runtime package; make runtime DLLs discoverable on PATH |
| OpenCL runtime supplied by the Intel Arc driver | Native H3 video (qualified on Intel Arc Pro B60) |
| [FFmpeg](https://ffmpeg.org/download.html) executable on PATH | Video/MP4 muxing |
| Exact compatible model weights, encoders, VAEs and required adapters | Your chosen recipe; [model downloads](MODEL_DOWNLOADS.md) |

The package does **not** bundle the vendor runtimes, FFmpeg or large model weights. The NVIDIA driver alone does not necessarily install cuBLAS. You do not need the CUDA toolkit to use the Intel OpenCL or Vulkan engine. PowerShell is only an example terminal; Command Prompt also works. The standard Windows runtime and drivers are prerequisites, not dependencies on a developer's machine.

## First check

Run from the extracted folder:

```powershell
.\rupokar.exe --version
.\rupokar.exe doctor
.\rupokar.exe config
ffmpeg -version
```

If a Windows loader error names a missing DLL, install the corresponding official runtime before retrying. On a Vulkan-only system, select the Vulkan-compatible recipe/backend rather than installing CUDA unnecessarily. The required CUDA architecture and driver compatibility depend on the bundled build and hardware; not every NVIDIA GPU is qualified. Native NVIDIA video is outside this preview scope.

## Optional ComfyUI

Install ComfyUI only if you want its graphical workflow interface. Copy the included `integrations/comfyui` folder into your own ComfyUI `custom_nodes` folder. Its Python node communicates with the local Rupokar server. Standard ComfyUI itself requires its normal Python/PyTorch environment; optional third-party workflow enhancements have their own dependencies. None of these are required by the standalone inference engine.

The user's files, paths and output folder are configured locally. No development machine, custom private node, local network share or cloud service is required.

See [Getting started](GETTING_STARTED.md) for installation, local file paths and rollback.
