﻿# Qwen3.8-27B-Q3_K_S TurboQuant (TBQ3_0) Server Runner
# Architecture: Qwen3.5 Dense 27B (64 blocks, 24 Q heads, 4 KV heads, head_dim: 256)
# KV Cache: TBQ3_0 (3.125 bpw) - Ultra-compact VRAM footprint!
# Placement: Attn/norms on GPU, FFN blocks 0..49 on CPU, tail on GPU

$llamaBin = "C:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release"
$modelPath = "D:\kaskad-turbo\Qwen3.8-27B-Q3_K_S-turbo-q2_k.gguf"
$templatePath = "C:\Users\mshat\Desktop\cascade\configs\qwen_chat_template.jinja"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Запуск Qwen3.8-27B с TurboQuant (TBQ3_0) KV Cache " -ForegroundColor Green
Write-Host "   - Model: $modelPath" -ForegroundColor Gray
Write-Host "   - KV Cache: TBQ3_0 (3.125 bpw)" -ForegroundColor Gray
Write-Host "   - Context: 32768 tokens" -ForegroundColor Gray
Write-Host "   - Flash Attention: ON (D=256 TBQ3 native CUDA kernel)" -ForegroundColor Gray
Write-Host "==========================================================" -ForegroundColor Cyan

& "$llamaBin\llama-server.exe" `
  -m "$modelPath" `
  --spec-type draft-mtp `
  --spec-draft-n-max 2 `
  -ngl 99 `
  -ot "blk\.([0-9]|[1-4][0-9])\.ffn_(up|gate|down)=CPU" `
  --chat-template-file "$templatePath" `
  -fa on `
  -c 65536 `
  -ctk tbq3 `
  -ctv tbq3 `
  -t 16 `
  --host 127.0.0.1 `
  --port 8080
