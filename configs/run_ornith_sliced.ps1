# ==============================================================================
# All-In-One Unified Launcher: Ornith TurboQuant Sliced (Code+Ru+En)
# ==============================================================================
# 1. Запуск llama-server с оптимизированной моделью без CJK балласта:
#    D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp-CodeRuEn.gguf
# 2. Монолитный Contiguous словарь 158 779 токенов (чистый код, русский, английский)
# 3. TurboQuant TBQ3 (3.125 bpw) + MTP Speculative Decoding + Physics-CDCL Gate
# 4. Высвобождено ~250 МБ VRAM: уменьшен оффлоад на CPU (--n-cpu-moe 28 вместо 30)
# 5. Автоматический запуск Elastic Context Bridge и открытие Web UI
# ==============================================================================

$llamaBin = "C:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release"
$modelPath = "D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp-CodeRuEn.gguf"
$templatePath = "C:\Users\mshat\Desktop\cascade\configs\qwen_chat_template.jinja"
$bridgeScript = "C:\Users\mshat\Desktop\cascade\configs\elastic_bridge.py"

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "   ORNITH-1.5-35B SLICED (CODE+RU+EN) + TURBOQUANT + CDCL GATE  " -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Cyan

# Проверка порта 8080
$port8080Active = Test-NetConnection -ComputerName 127.0.0.1 -Port 8080 -InformationLevel Quiet -WarningAction SilentlyContinue

$serverProc = $null

if ($port8080Active) {
    Write-Host "[OK] llama-server уже запущен на порту 8080." -ForegroundColor Yellow
} else {
    Write-Host "[1/3] Запуск ядра llama-server со срезанным словарем (158k токенов)..." -ForegroundColor Cyan
    
    $serverArgs = @(
        "-m", "`"$modelPath`"",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
        "--spec-cdcl-gate",
        "-ngl", "99",
        "--n-cpu-moe", "28",
        "--chat-template-file", "`"$templatePath`"",
        "-fa", "on",
        "-c", "65536",
        "-ctk", "tbq3",
        "-ctv", "tbq3",
        "-np", "1",
        "-t", "6",
        "--cache-prompt",
        "--cache-reuse", "64",
        "-sps", "0.0",
        "--host", "127.0.0.1",
        "--port", "8080"
    )

    $mmprojPath = "D:\LLM Models\mmproj-Ornith-1.5-35B-BF16.gguf"
    if (Test-Path $mmprojPath) {
        $serverArgs += @("--mmproj", "`"$mmprojPath`"")
        Write-Host "[Vision] Обнаружен проектор mmproj: мультимодальность включена!" -ForegroundColor Magenta
    }

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = "$llamaBin\llama-server.exe"
    $psi.Arguments = $serverArgs -join " "
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $false

    $serverProc = [System.Diagnostics.Process]::Start($psi)

    Write-Host "Ожидание инициализации весов в VRAM..." -ForegroundColor Gray
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        if (Test-NetConnection -ComputerName 127.0.0.1 -Port 8080 -InformationLevel Quiet -WarningAction SilentlyContinue) {
            $ready = $true
            break
        }
    }

    if (-not $ready) {
        Write-Host "[ОШИБКА] llama-server не ответил за 60 секунд." -ForegroundColor Red
        if ($serverProc -and -not $serverProc.HasExited) { $serverProc.Kill() }
        exit 1
    }
    Write-Host "[OK] Модель успешно загружена в GPU VRAM!" -ForegroundColor Green
}

# 2. Открытие браузера
Write-Host "[2/3] Открытие интерфейса в браузере: http://127.0.0.1:8085" -ForegroundColor Cyan
Start-Job -ScriptBlock {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:8085"
} | Out-Null

# 3. Запуск Elastic Context Bridge
Write-Host "[3/3] Запуск Elastic Context Bridge (интеллектуальный контроль мыслей)..." -ForegroundColor Cyan
Write-Host "Для остановки сервера просто нажми Ctrl+C в этом окне.`n" -ForegroundColor DarkGray

try {
    & python $bridgeScript --host 127.0.0.1 --port 8085 --target-url "http://127.0.0.1:8080" --sliding-window 1
} finally {
    Write-Host "`nОстановка сервисов..." -ForegroundColor Yellow
    if ($serverProc -and -not $serverProc.HasExited) {
        Write-Host "Завершение llama-server..." -ForegroundColor Gray
        $serverProc.Kill()
    }
    Write-Host "Все процессы чисто остановлены." -ForegroundColor Green
}
