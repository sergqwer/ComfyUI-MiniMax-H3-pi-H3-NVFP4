# MiniMax H3 + pi-H3 NVFP4 for ComfyUI - Windows installer.
# Creates a separate ComfyUI v0.46.3 with a pinned Python 3.13 venv, the custom nodes the workflow needs, the
# models and run_comfyui.cmd. Re-running it is safe: finished steps are skipped.
#
#   install.cmd [InstallDir] [-SkipModels] [-ModelsDir D:\models]
#
# Windows PowerShell 5.1 compatible, ASCII only.
param(
    [string]$InstallDir = "",
    [string]$ModelsDir = "",
    [switch]$SkipModels,
    [switch]$Yes
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI.git"
$COMFY_TAG = "v0.46.3"
$PIFLOW_REPO = "https://github.com/Lakonik/ComfyUI-piFlow.git"
$PIFLOW_COMMIT = "4355cc47944e3dbfb175d5f4be3f5af0cfdc08f1"
$SPARK_ZIP = "ComfyUI-Spark-H3-0.2.0-windows-x86_64-sm120-cu130.zip"
$SPARK_URL = "https://github.com/zechengtang/Spark-H3/releases/download/comfyui-v0.2.0/$SPARK_ZIP"
$SPARK_SHA256 = "87034b19523bd02090bb54f7fae1f872ff5edbff9b60ec8ae1de93938ef8ca23"
$TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
$TORCH_PKGS = @("torch==2.13.0+cu130", "torchvision==0.28.0+cu130", "torchaudio==2.11.0+cu130")
$TRITON_PKG = "triton-windows==3.7.1.post27"
$PY_VERSION = "3.13"

$KitRoot = Split-Path -Parent $PSScriptRoot
$KitName = "ComfyUI-MiniMax-H3-pi-H3-NVFP4"

function Say($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Warn($msg) { Write-Host "WARNING: $msg" -ForegroundColor Yellow }
function Fail($msg) { Write-Host ""; Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

# Native tools write progress and warnings to stderr; under "Stop" Windows PowerShell 5.1 turns redirected stderr
# into a terminating error, so native calls run under "Continue" and are judged by their exit code only.
function Run {
    param([string]$Exe, [string[]]$ArgList)
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $Exe @ArgList } finally { $ErrorActionPreference = $old }
    if ($LASTEXITCODE -ne 0) { Fail "'$Exe $($ArgList -join ' ')' failed with exit code $LASTEXITCODE" }
}

function Test-Native {
    param([string]$Exe, [string[]]$ArgList)
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { & $Exe @ArgList 2>&1 | Out-Null } finally { $ErrorActionPreference = $old }
    return ($LASTEXITCODE -eq 0)
}

function Get-NativeOutput {
    param([string]$Exe, [string[]]$ArgList)
    $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { $out = & $Exe @ArgList 2>$null } finally { $ErrorActionPreference = $old }
    if ($LASTEXITCODE -ne 0) { return $null }
    return $out
}

function Has($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
}

function Confirm-Step($question) {
    if ($Yes) { return $true }
    $a = Read-Host "$question [Y/n]"
    return ($a -eq "" -or $a -match "^[yY]")
}

# ---------------------------------------------------------------- target folder
if ($InstallDir -eq "") { $InstallDir = Join-Path (Get-Location) "ComfyUI-H3" }
$InstallDir = [IO.Path]::GetFullPath($InstallDir)
if ($InstallDir.Length -gt 60) {
    Warn "install path is long ($($InstallDir.Length) chars). Windows MAX_PATH (260) can break Triton caches; a short path such as D:\AI\H3 is safer."
}
$Comfy = Join-Path $InstallDir "ComfyUI"
$Py = Join-Path $Comfy ".venv\Scripts\python.exe"
if ($ModelsDir -eq "") { $ModelsDir = Join-Path $Comfy "models" }
Write-Host "MiniMax H3 + pi-H3 NVFP4 installer"
Write-Host "  install dir: $InstallDir"
Write-Host "  models dir:  $ModelsDir"

# ---------------------------------------------------------------- GPU and driver
Say "Checking the GPU and driver"
if (-not (Has "nvidia-smi")) { Fail "nvidia-smi not found: install the NVIDIA driver first." }
$gpu = (& nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader,nounits | Select-Object -First 1)
$parts = $gpu.Split(",") | ForEach-Object { $_.Trim() }
$gpuName = $parts[0]; $cc = [double]$parts[1]; $vramMiB = [int]$parts[2]; $driver = $parts[3]
Write-Host "  $gpuName, compute capability $cc, $([math]::Round($vramMiB / 1024, 1)) GB, driver $driver"
if ($cc -lt 12.0) { Fail "an RTX 50 series / Blackwell GPU (compute capability 12.0) is required: the DiT runs NVFP4 tensor-core GEMMs and the Spark-H3 sm120 attention kernels." }
$smi = (& nvidia-smi) -join "`n"
if ($smi -match "CUDA Version:\s*([0-9]+)\.([0-9]+)") {
    if ([int]$Matches[1] -lt 13) { Fail "the driver supports CUDA $($Matches[1]).$($Matches[2]); CUDA 13.0 or newer is required. Update the NVIDIA driver." }
}
if ($vramMiB -lt 30000) { Warn "tested on 32 GB of VRAM only; with less, ComfyUI offloads weights and generation is slower (untested)." }

# ---------------------------------------------------------------- disk
$drive = (Split-Path -Qualifier $InstallDir)
$free = (Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$drive'").FreeSpace / 1GB
Write-Host "  free space on ${drive}: $([math]::Round($free, 0)) GB"
if ((-not $SkipModels) -and $free -lt 70) { Fail "about 70 GB of free space is needed (models 37 GB, Python packages ~10 GB, caches)." }

# ---------------------------------------------------------------- git and Python
Say "Checking git and Python $PY_VERSION"
if (-not (Has "git")) {
    if ((Has "winget") -and (Confirm-Step "git is not installed. Install it with winget?")) {
        Run "winget" @("install", "-e", "--id", "Git.Git", "--source", "winget", "--accept-package-agreements", "--accept-source-agreements")
        Refresh-Path
    }
    if (-not (Has "git")) { Fail "git is required: https://git-scm.com/download/win" }
}
$basePy = $null
if (Has "py") { $basePy = Get-NativeOutput "py" @("-$PY_VERSION", "-c", "import sys; print(sys.executable)") }
if (-not $basePy) {
    if ((Has "winget") -and (Confirm-Step "Python $PY_VERSION is not installed. Install it with winget (python.org build)?")) {
        Run "winget" @("install", "-e", "--id", "Python.Python.$PY_VERSION", "--scope", "user", "--source", "winget", "--accept-package-agreements", "--accept-source-agreements")
        Refresh-Path
        if (Has "py") { $basePy = Get-NativeOutput "py" @("-$PY_VERSION", "-c", "import sys; print(sys.executable)") }
        if (-not $basePy) {
            $cand = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
            if (Test-Path $cand) { $basePy = $cand }
        }
    }
    if (-not $basePy) { Fail "Python $PY_VERSION (64-bit, from python.org) is required." }
}
$basePy = "$basePy".Trim()
Write-Host "  Python: $basePy"
# Triton compiles a small C launcher per kernel against Python.h and python3XX.lib; embedded Python lacks them.
$pyDev = Get-NativeOutput $basePy @("-c", "import sys, os, sysconfig; inc = sysconfig.get_paths()['include']; lib = os.path.join(sys.base_prefix, 'libs', 'python%d%d.lib' % sys.version_info[:2]); print(os.path.exists(os.path.join(inc, 'Python.h')) and os.path.exists(lib))")
if ("$pyDev".Trim() -ne "True") { Fail "this Python has no development files (include\Python.h, libs\python313.lib) that Triton needs. Install Python $PY_VERSION from python.org (not the embedded or Microsoft Store build)." }

# ---------------------------------------------------------------- ComfyUI
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
if (-not (Test-Path (Join-Path $Comfy "main.py"))) {
    Say "Cloning ComfyUI $COMFY_TAG"
    Run "git" @("-c", "core.autocrlf=false", "clone", "--depth", "1", "--branch", $COMFY_TAG, $COMFY_REPO, $Comfy)
} else {
    Say "ComfyUI already present: $Comfy"
}
Say "Applying the ComfyUI patches (optional, each one is checked first)"
foreach ($patch in Get-ChildItem (Join-Path $KitRoot "patches\comfyui-v0.46.3\*.patch") | Sort-Object Name) {
    if (Test-Native "git" @("-C", $Comfy, "apply", "--reverse", "--check", $patch.FullName)) {
        Write-Host "  already applied: $($patch.Name)"
    } elseif (Test-Native "git" @("-C", $Comfy, "apply", "--check", $patch.FullName)) {
        Run "git" @("-C", $Comfy, "apply", $patch.FullName)
        Write-Host "  applied: $($patch.Name)"
    } else {
        Warn "$($patch.Name) does not apply to this ComfyUI checkout; skipped (the workflow still works, see README)."
    }
}

# ---------------------------------------------------------------- Python environment
if (-not (Test-Path $Py)) {
    Say "Creating the Python venv"
    Run $basePy @("-m", "venv", (Join-Path $Comfy ".venv"))
}
Say "Installing PyTorch 2.13 (CUDA 13.0)"
Run $Py @("-m", "pip", "install", "--upgrade", "pip")
Run $Py (@("-m", "pip", "install") + $TORCH_PKGS + @("--index-url", $TORCH_INDEX))
Say "Installing ComfyUI requirements and Triton (pinned versions)"
$constraints = Join-Path $KitRoot "install\constraints.txt"
Run $Py @("-m", "pip", "install", "-r", (Join-Path $Comfy "requirements.txt"), "-c", $constraints)
Run $Py @("-m", "pip", "install", $TRITON_PKG, "huggingface_hub", "hf_xet", "-c", $constraints)

# ---------------------------------------------------------------- custom nodes
$Nodes = Join-Path $Comfy "custom_nodes"
Say "ComfyUI-piFlow (pi-Flow sampler, LakonLab adapter loader, DWD decode)"
$piflow = Join-Path $Nodes "ComfyUI-piFlow"
if (-not (Test-Path (Join-Path $piflow ".git"))) { Run "git" @("clone", $PIFLOW_REPO, $piflow) }
Run "git" @("-C", $piflow, "fetch", "--quiet", "origin")
Run "git" @("-C", $piflow, "checkout", "--quiet", $PIFLOW_COMMIT)

Say "ComfyUI-Spark-H3 0.2.0 (sparse attention, sm120 build)"
$spark = Join-Path $Nodes "ComfyUI-Spark-H3"
if (-not (Test-Path (Join-Path $spark "install.py"))) {
    $dl = Join-Path $InstallDir "downloads"
    New-Item -ItemType Directory -Force -Path $dl | Out-Null
    $zip = Join-Path $dl $SPARK_ZIP
    if (-not (Test-Path $zip)) { Run "curl.exe" @("-L", "--fail", "--retry", "3", "-o", $zip, $SPARK_URL) }
    # .NET instead of Get-FileHash / Expand-Archive: no dependency on PowerShell module autoloading
    $fs = [IO.File]::OpenRead($zip)
    try { $sha = -join ([Security.Cryptography.SHA256]::Create().ComputeHash($fs) | ForEach-Object { $_.ToString("x2") }) } finally { $fs.Close() }
    if ($sha -ne $SPARK_SHA256) { Remove-Item $zip; Fail "Spark-H3 archive checksum mismatch ($sha); run the installer again." }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $tmp = Join-Path $dl "spark-extract"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    [IO.Compression.ZipFile]::ExtractToDirectory($zip, $tmp)
    if (Test-Path $spark) { Remove-Item -Recurse -Force $spark }
    Move-Item (Join-Path $tmp "ComfyUI-Spark-H3") $spark
    Remove-Item -Recurse -Force $tmp
}
Run $Py @((Join-Path $spark "install.py"), "--kitchen-implementation", "0.2.37", "--no-source-fallback")

Say "$KitName (fused kernels and engine options)"
$kitDst = Join-Path $Nodes $KitName
if ((Resolve-Path $KitRoot).Path -ne $kitDst) {
    & robocopy $KitRoot $kitDst /MIR /XD ".git" "__pycache__" /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Fail "copying the node pack failed (robocopy $LASTEXITCODE)" }
    $global:LASTEXITCODE = 0
}

# ---------------------------------------------------------------- models
if (-not $SkipModels) {
    Say "Downloading the models (~37 GB; files already present with the right size are kept)"
    $env:HF_XET_HIGH_PERFORMANCE = "1"
    $env:HF_HUB_DISABLE_TELEMETRY = "1"
    Run $Py @("-s", (Join-Path $KitRoot "install\download_models.py"), $ModelsDir)
    if ($ModelsDir -ne (Join-Path $Comfy "models")) {
        $yaml = Join-Path $Comfy "extra_model_paths.yaml"
        $m = $ModelsDir.Replace("\", "/")
        @("h3_models:", "    base_path: $m", "    diffusion_models: diffusion_models", "    loras: loras",
          "    text_encoders: text_encoders", "    vae: vae") | Set-Content -Encoding ASCII $yaml
        Write-Host "  wrote $yaml"
    }
}

# ---------------------------------------------------------------- workflow, check, launcher
$wf = Join-Path $Comfy "user\default\workflows"
New-Item -ItemType Directory -Force -Path $wf | Out-Null
Copy-Item (Join-Path $KitRoot "example_workflows\MiniMax-H3-pi-H3-NVFP4.json") $wf -Force

Say "Checking the installation (CUDA, Triton, NVFP4, Spark kernels, NVENC)"
$tc = Join-Path $InstallDir "tc"
New-Item -ItemType Directory -Force -Path $tc | Out-Null
$env:TRITON_CACHE_DIR = $tc
$old = $ErrorActionPreference; $ErrorActionPreference = "Continue"
try { & $Py -s (Join-Path $KitRoot "install\smoke_test.py") $Comfy } finally { $ErrorActionPreference = $old }
$smoke = $LASTEXITCODE
if ($smoke -eq 1) { Fail "the installation check failed (see above)." }
$nvenc = ($smoke -eq 0)

$cmd = @(
    "@echo off",
    "rem MiniMax H3 + pi-H3 NVFP4 - ComfyUI launcher (written by install.ps1)",
    "setlocal",
    "cd /d ""%~dp0ComfyUI""",
    "set ""TRITON_CACHE_DIR=%~dp0tc""",
    "set CUDA_DEVICE_ORDER=PCI_BUS_ID",
    "set PYTHONUNBUFFERED=1",
    "set HF_HUB_DISABLE_TELEMETRY=1"
)
if ($nvenc) { $cmd += "set COMFY_H264_ENCODER=h264_nvenc" }
$cmd += """.venv\Scripts\python.exe"" -s main.py --auto-launch --reserve-vram 1.0 --bf16-vae --use-pytorch-cross-attention --fp16-intermediates %*"
$launcher = Join-Path $InstallDir "run_comfyui.cmd"
[IO.File]::WriteAllText($launcher, (($cmd -join "`r`n") + "`r`n"), [Text.Encoding]::ASCII)

Say "Done"
Write-Host "  start:    $launcher"
Write-Host "  open:     http://127.0.0.1:8188  ->  Workflows -> MiniMax-H3-pi-H3-NVFP4"
if (-not $nvenc) { Write-Host "  NVENC was not available: videos are encoded with libx264 on the CPU (slower save)." }
Write-Host "  The first run at each new clip length compiles Triton kernels (5-60 s, cached in $tc)."
