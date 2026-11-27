# Run Elastic Context Bridge (Port 8085 -> llama-server on Port 8080)
# Automatically enables:
# 1. Sliding Thought Retention (preserves 100% of reasoning for the current turn, zero amnesia)
# 2. Context Bloat Prevention (archives older thoughts to RAM, keeping prefill <0.5s)
# 3. Dynamic Generation Budget (elastically expands max_tokens from 512 up to 16384)

$pythonExe = "python"
$bridgeScript = "C:\Users\mshat\Desktop\cascade\configs\elastic_bridge.py"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "    Запуск Elastic Context Bridge (Smart CoT Retention)   " -ForegroundColor Green
Write-Host "    - Входной порт для WebUI/Клиентов: http://127.0.0.1:8085" -ForegroundColor Yellow
Write-Host "    - Пересылка в llama-server:        http://127.0.0.1:8080" -ForegroundColor Gray
Write-Host "    - Скользящее окно мыслей:          1 последний ход (100% точность)" -ForegroundColor Gray
Write-Host "==========================================================" -ForegroundColor Cyan

& $pythonExe $bridgeScript --host 127.0.0.1 --port 8085 --target-url "http://127.0.0.1:8080" --sliding-window 1
