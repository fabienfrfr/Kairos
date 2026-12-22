# Installs what is missing (uv, Python 3.12, the CUDA build of PyTorch, this project) and starts the training.
# Run it with train.bat. Rerun the same command to resume: checkpoints are in checkpoints\kairos-multimodal\<Name>.
param(
    [string]$Name = "",  # optional; omitted -> derived from the arguments (e.g. pilot-mae-transition-diffusion)
    [string]$BatchSize = "auto",
    [switch]$Check
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Invoke-Checked {
    param([string]$Label)
    if ($LASTEXITCODE -ne 0) { throw "$Label failed with exit code $LASTEXITCODE" }
}

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    throw "nvidia-smi was not found. Install the NVIDIA driver first (version 570 or newer for an RTX 50 series card)."
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..."
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    uv venv --python 3.12 .venv
    Invoke-Checked "uv venv"
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path ".git")) { $env:SETUPTOOLS_SCM_PRETEND_VERSION = "0.0.0" }

# --torch-backend=auto reads the NVIDIA driver and picks the matching CUDA build of PyTorch (plain PyPI has a CPU-only torch on Windows)
uv pip install --python $py --torch-backend=auto torch
Invoke-Checked "installing PyTorch"
uv pip install --python $py --torch-backend=auto -e .
Invoke-Checked "installing the project"

$argsList = @("scripts\training\train_gpu.py")
if ($Name) { $argsList += @("--name", $Name) }
$argsList += @("--batch-size", $BatchSize)
if ($Check) { $argsList += "--check" }
& $py @argsList
exit $LASTEXITCODE
