# MiniMax H3 + pi-H3, NVFP4 — fast video + audio in ComfyUI on Windows (RTX 50)

A ready-to-run ComfyUI setup for **MiniMax H3** text / first-frame / last-frame to **video with audio**, distilled to
4 steps by **pi-H3** and quantized to **NVFP4 GPTQ** for RTX 50 series GPUs:

- **~12.5 s for a 5 s clip, ~27.5 s for a 10 s clip** (1344x768, 24 fps, with audio, RTX 5090) — the usual
  INT8 pi-H3 workflow needs 45-50 s for 10 s, pi-H3 on the BF16 model 81-89 s;
- quality close to BF16 (per-step teacher-forcing error and PSNR on the
  [model card](https://huggingface.co/Maximilian228/MiniMax-H3-pi-H3-NVFP4-GPTQ));
- one Windows installer: pinned ComfyUI, PyTorch, Triton, custom nodes, models, workflow and a launcher, so the
  workflow opens and runs exactly as tested.

Models: [Maximilian228/MiniMax-H3-pi-H3-NVFP4-GPTQ](https://huggingface.co/Maximilian228/MiniMax-H3-pi-H3-NVFP4-GPTQ)
+ the VAEs from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3).

[Українською](README.uk.md)

## Requirements

| | |
|---|---|
| GPU | NVIDIA RTX 50 series / Blackwell (compute capability 12.0). Tested: RTX 5090, 32 GB. NVFP4 tensor cores and the Spark-H3 sm120 kernels do not exist on older GPUs. |
| Driver | one that reports **CUDA Version 13.0 or newer** in `nvidia-smi` |
| OS | Windows 10 / 11, 64-bit |
| RAM | 64 GB recommended (the text encoder and the DiT are kept in RAM between runs) |
| Disk | ~70 GB: models 37 GB, Python packages ~10 GB, caches |
| Software | git and Python 3.13 from python.org — the installer offers to install both with `winget` |

No Visual Studio and no CUDA Toolkit are needed (see [Triton on Windows](#triton-on-windows)).

## Install

```bat
git clone https://github.com/sergqwer/ComfyUI-MiniMax-H3-pi-H3-NVFP4
ComfyUI-MiniMax-H3-pi-H3-NVFP4\install.cmd D:\AI\H3
```

Use a **short** install path (Windows' 260-character path limit can break Triton's cache). Options:

| | |
|---|---|
| `-ModelsDir D:\models` | put / find the models in another folder (an `extra_model_paths.yaml` is written) |
| `-SkipModels` | skip the 37 GB download |
| `-Yes` | do not ask before installing git / Python with winget |

The installer:

1. checks the GPU (sm_120), the driver (CUDA 13+), free disk space, git and Python 3.13 with its development files;
2. clones **ComfyUI v0.46.3** and applies two optional patches (each checked with `git apply --check`);
3. creates `ComfyUI\.venv` and installs **PyTorch 2.13.0 + CUDA 13.0**, ComfyUI's requirements and
   **triton-windows 3.7.1**, all pinned to the tested versions (`install/constraints.txt`);
4. installs the custom nodes: [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) at a pinned commit,
   [ComfyUI-Spark-H3](https://github.com/zechengtang/Spark-H3) 0.2.0 (the sm120 Windows release, SHA-256 checked,
   with its prebuilt kernel wheel) and this node pack;
5. downloads the five model files (skips files that are already there with the right size);
6. copies the workflow, runs a check (CUDA, a Triton test kernel, an NVFP4 GEMM, the Spark kernels, NVENC) and
   writes `run_comfyui.cmd`.

Running it again is safe: finished steps are skipped.

## Run

1. `D:\AI\H3\run_comfyui.cmd` — the browser opens http://127.0.0.1:8188.
2. **Workflows -> MiniMax-H3-pi-H3-NVFP4** (also under *Templates -> custom nodes*).
3. Write the prompt in *MiniMax H3 Image To Video* (keep the `integrated_multimodal_description:` prefix), set the
   length in seconds in *Frame Count*, press **Run**. The video with audio lands in `ComfyUI\output\video\`.

For a first / last frame, enable the *Load Image* + *Image Scale* nodes (select them, Ctrl+B).
Keep **steps = 4**: the pi-H3 4-step adapter is merged into the DiT; the adapter slot only loads the DWD pixel head.

### What takes time

| | RTX 5090 |
|---|---|
| 5 s clip, same length as the previous run | ~12.5 s |
| 10 s clip, same length as the previous run | ~27.5 s |
| new prompt (text encoder runs, the DiT comes back to VRAM) | +~3 s |
| first run at a clip length never used before (Triton compiles ~50 Spark planner kernels once, cached on disk) | +5-60 s |
| first run after a much longer clip | +up to ~20 s once |
| 20 s / 30 s clip | ~80 s / ~170 s |

## Triton on Windows

Spark-H3's block planner and this pack's fused kernels are written in [Triton](https://github.com/triton-lang/triton).
Triton has no official Windows build; the installer uses the community port
[triton-windows](https://github.com/woct0rdho/triton-windows) **3.7.1.post27**, which matches PyTorch 2.13.

**What it needs**
- Python **from python.org** (or `winget install Python.Python.3.13`): Triton compiles a small C launcher for every
  kernel against `include\Python.h` and `libs\python313.lib` of the base Python. The *embedded* Python of ComfyUI
  portable and the Microsoft Store Python lack these files — the installer stops with a message if they are missing.
- Nothing else: triton-windows ships its own C compiler (TinyCC) and the CUDA bits it needs (`ptxas`, `cuda.h`,
  libdevice). No Visual Studio, no CUDA Toolkit. The NVIDIA driver must support CUDA 13.0.

**Cache.** Compiled kernels go to `TRITON_CACHE_DIR`; `run_comfyui.cmd` sets it to `<install dir>\tc`. Kernels that
depend on the clip length are compiled once per length (5-60 s on the first run) and then load from the cache, also
after restarts. Keep the path short: cache entries are long hash names, and Windows' 260-character limit applies
unless long paths are enabled.

**Check it** (the installer runs this check too):

```bat
cd /d D:\AI\H3\ComfyUI
.venv\Scripts\python.exe -s custom_nodes\ComfyUI-MiniMax-H3-pi-H3-NVFP4\install\smoke_test.py .
```

**If it fails**

| Symptom | Fix |
|---|---|
| `Python.h: No such file or directory` / `cannot find python313.lib` | install Python 3.13 from python.org, recreate the venv (delete `ComfyUI\.venv`, run the installer again) |
| `tcc` or `ptxas` blocked / deleted | your antivirus quarantined them: restore and allow `...\.venv\Lib\site-packages\triton\` |
| `FileNotFoundError` / `PermissionError` under the cache folder | path too long or a stale cache: use a short install path, delete the `tc` folder |
| `CUDA driver version is insufficient` | update the NVIDIA driver (CUDA 13.0+) |
| errors after updating packages | re-run the installer: it puts the pinned versions back |

Using ComfyUI portable instead of the installer: copy the `include` and `libs` folders of a python.org Python 3.13
(same minor version as `python_embeded`) next to `python_embeded\python.exe`, then
`python_embeded\python.exe -m pip install triton-windows==3.7.1.post27`.

## What is in this repository

| Path | |
|---|---|
| `__init__.py`, `rmsmod.py`, `h3_fusion.py` | the node pack: **H3 Fused Modulation (Spark)** — RMSNorm + modulation and gated residuals in fused Triton kernels, keeping Spark's attention; **H3 Engine Options** — DWD pixels finished on the GPU, Spark top-k per step (`0.05,0.05,0.10,0.10`), NVFP4 input scales from the fused norm's row maxima. Also an exact, faster NVFP4 `amax`, and a larger stack for ComfyUI's worker thread (comfy_aimdo overflowed the default one on a 30 s clip). |
| `example_workflows/MiniMax-H3-pi-H3-NVFP4.json` | the workflow |
| `patches/comfyui-v0.46.3/0001-minimax-mlp-token-chunks.patch` | runs the DiT MLP in 32768-token chunks (exact): long clips do not need one 8+ GB intermediate (`H3_FF_TOKEN_CHUNK`, 0 = off) |
| `patches/comfyui-v0.46.3/0002-video-nvenc-gpu-yuv.patch` | video save: RGB -> YUV 4:2:0 for the whole clip on the GPU, and H.264 on NVENC when `COMFY_H264_ENCODER=h264_nvenc` (set by `run_comfyui.cmd` if the check passed): save 2.2 s -> 0.7 s |
| `install/` | `install.ps1`, pinned versions (`constraints.txt`), model download, the check |

The exact-vs-approximate status of every speedup, the measurements and the rejected options are in the
[model card](https://huggingface.co/Maximilian228/MiniMax-H3-pi-H3-NVFP4-GPTQ).

**Manual install into an existing ComfyUI** (not tested beyond this exact set): ComfyUI v0.46.3, Python 3.13,
torch 2.13.0+cu130, triton-windows 3.7.1.post27, ComfyUI-piFlow @ `4355cc4`, ComfyUI-Spark-H3 0.2.0 (run its
`install.py`), this repository in `custom_nodes`, the patches with `git apply`, the five model files, and the launch
flags from `run_comfyui.cmd`: `--reserve-vram 1.0 --bf16-vae --use-pytorch-cross-attention --fp16-intermediates`.

## Known issues

- Spark-H3 0.2.0 lists ComfyUI 0.38-0.44 as supported; this setup is tested on 0.46.3 only.
- The first run at every new clip length is slower (Triton compiles, see above).
- `--reserve-vram 1.0` keeps 1 GB of VRAM free for Windows; with less, WDDM starts moving data to system RAM and
  everything gets much slower.

## License

- Code in this repository: Apache License 2.0 ([LICENSE](LICENSE)). `h3_fusion.py` is taken unchanged from
  [ComfyUI-sol-attn](https://github.com/Saganaki22/ComfyUI-sol-attn) (Apache 2.0).
- `patches/`: changes to ComfyUI, licensed under ComfyUI's GPL-3.0.
- The models are **Model Derivatives of MiniMax H3** under the **MiniMax H3 Community License Agreement**: it does not
  apply in the EU, the UK, South Korea and the USA, and it comes with an Acceptable Use Policy (for example, disclose
  machine-generated content when you publish it). See [NOTICE](NOTICE) and the model card.

MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights Reserved.

Credits: MiniMax (MiniMax H3), Comfy-Org (ComfyUI, repackaged weights, VAEs), Lakonik / Hansheng Chen (pi-H3,
ComfyUI-piFlow), zechengtang (Spark-H3), Saganaki22 (ComfyUI-sol-attn), woct0rdho (triton-windows), Qwen (Qwen3-VL).
