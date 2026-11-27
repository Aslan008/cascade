# Script to download and update llama.cpp to build b10930 (CUDA 12.4)
# Needed for Nanbeige 4.2 architecture support (merged in b10159+)

param(
    [string]$TargetDir = "C:\llama",
    [string]$Tag = "b10930"
)

$ErrorActionPreference = "Stop"

$binUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/llama-$Tag-bin-win-cuda-12.4-x64.zip"
$cudartUrl = "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/cudart-llama-bin-win-cuda-12.4-x64.zip"

$tempDir = Join-Path $env:TEMP "llama_update_$Tag"
New-Item -ItemType Directory -Path $tempDir -Force | Out-Null

$binZip = Join-Path $tempDir "llama_bin.zip"
$cudartZip = Join-Path $tempDir "cudart.zip"

Write-Host "Downloading llama.cpp $Tag (CUDA 12.4)..." -ForegroundColor Cyan
Invoke-WebRequest -Uri $binUrl -OutFile $binZip
Write-Host "Downloading CUDA runtime..." -ForegroundColor Cyan
Invoke-WebRequest -Uri $cudartUrl -OutFile $cudartZip

Write-Host "Extracting to $TargetDir..." -ForegroundColor Cyan
Expand-Archive -Path $binZip -DestinationPath $TargetDir -Force
Expand-Archive -Path $cudartZip -DestinationPath $TargetDir -Force

Remove-Item -Path $tempDir -Recurse -Force
Write-Host "Update completed successfully! llama-server version:" -ForegroundColor Green
& "$TargetDir\llama-server.exe" --version
