# Ornith-1.5-35B-A3B TurboQuant (TBQ3_0) + MTP Server Runner
# Architecture: Qwen3.5-MoE (40 layers, 16 Q heads, 2 KV heads, head_dim: 256)
# KV Cache: TBQ3_0 (3.125 bpw) - 2.72x smaller than Q8_0, 26.5% smaller than Q4_0
# MTP: Native Qwen Draft-MTP speculation

$llamaBin = "C:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release"
$modelPath = "D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp.gguf"

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host " Запуск Ornith-1.5-35B-A3B с TurboQuant (TBQ3_0) KV Cache " -ForegroundColor Green
Write-Host "   - Model: $modelPath" -ForegroundColor Gray
Write-Host "   - KV Cache: TBQ3_0 (3.125 bpw)" -ForegroundColor Gray
Write-Host "   - Context: 32768 tokens (KV Cache = ~500 MB VRAM!)" -ForegroundColor Gray
Write-Host "   - Flash Attention: ON (D=256 TBQ3 native CUDA kernel)" -ForegroundColor Gray
Write-Host "========================================================" -ForegroundColor Cyan

$mmprojArgs = @()
$mmprojPath = "D:\LLM Models\mmproj-Ornith-1.5-35B-BF16.gguf"
if (Test-Path $mmprojPath) {
    $mmprojArgs = @("--mmproj", "$mmprojPath")
    Write-Host "[Vision] Обнаружен проектор mmproj: мультимодальность включена!" -ForegroundColor Magenta
}

& "$llamaBin\llama-server.exe" `
  -m "$modelPath" `
  @mmprojArgs `
  --spec-type draft-mtp `
  --spec-draft-n-max 2 `
  -ngl 99 `
  --n-cpu-moe 30 `
  --chat-template-file "C:\Users\mshat\Desktop\cascade\configs\qwen_chat_template.jinja" `
  -fa on `
  -c 65536 `
  -ctk tbq3 `
  -ctv tbq3 `
  -t 16 `
  --host 127.0.0.1 `
  --port 8080
