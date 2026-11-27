# ==============================================================================
# Qwen3.8-27B TurboQuant Sliced — CODING EDITION (Prompt Lookup / N-gram Speculation)
# ==============================================================================
# Специализированный лаунчер для программирования, рефакторинга и IDE (Argent):
# 1. Спекулятивное декодирование N-gram: мгновенный драфт повторяющихся переменных,
#    конструкций, импортов, сигнатур и boilerplate кода (0 МБ затрат VRAM!).
# 2. Монолитный Contiguous словарь 158 907 токенов (чистый код, русский, английский).
# 3. 47 слоев FFN на GPU (RTX 4060) + 18 слоев на 6 P-ядрах Intel Core i7.
# 4. TurboQuant TBQ3 (3.125 bpw) KV-кэш + Prompt Caching для мгновенного префилла.
# ==============================================================================

$llamaBin = "C:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release"
$modelPath = "D:\kaskad-turbo\Qwen3.8-27B-Q3_K_S-turbo-q2_k-CodeRuEn.gguf"
$templatePath = "C:\Users\mshat\Desktop\cascade\configs\qwen_chat_template.jinja"
$bridgeScript = "C:\Users\mshat\Desktop\cascade\configs\elastic_bridge.py"

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "   QWEN3.8-27B CODING EDITION (PROMPT LOOKUP / N-GRAM ACCEL)     " -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host " Режим: Аппаратный поиск n-грамм в коде (0 МБ VRAM, ~1.5x-2.5x буст)" -ForegroundColor Yellow

# Проверка порта 8080
$port8080Active = Test-NetConnection -ComputerName 127.0.0.1 -Port 8080 -InformationLevel Quiet -WarningAction SilentlyContinue

$serverProc = $null

if ($port8080Active) {
    Write-Host "[OK] llama-server уже запущен на порту 8080." -ForegroundColor Yellow
} else {
    Write-Host "[1/3] Запуск ядра llama-server с N-gram спекуляцией для кода..." -ForegroundColor Cyan
    
    $serverArgs = @(
        "-m", "`"$modelPath`"",
        "--spec-type", "ngram-simple",
        "--spec-ngram-simple-size-n", "3",
        "--spec-ngram-simple-size-m", "4",
        "--spec-ngram-simple-min-hits", "1",
        "--spec-draft-n-max", "4",
        "-ngl", "99",
        "-np", "1",
        "-ot", "`"blk\.([0-9]|1[0-7])\.ffn_(up|gate|down)=CPU`"",
        "--chat-template-file", "`"$templatePath`"",
        "-fa", "on",
        "-c", "32768",
        "-ctk", "tbq3",
        "-ctv", "tbq3",
        "-t", "6",
        "--cache-prompt",
        "--cache-reuse", "64",
        "-sps", "0.0",
        "--host", "127.0.0.1",
        "--port", "8080"
    )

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
    Write-Host "[OK] Модель успешно загружена в GPU VRAM с N-gram ускорением кода!" -ForegroundColor Green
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
    & python $bridgeScript --host 127.0.0.1 --port 8085 --target-url "http://127.0.0.1:8080" --sliding-window 1 --max-ctx 32768
} finally {
    Write-Host "`nОстановка сервисов..." -ForegroundColor Yellow
    if ($serverProc -and -not $serverProc.HasExited) {
        Write-Host "Завершение llama-server..." -ForegroundColor Gray
        $serverProc.Kill()
    }
    Write-Host "Все процессы чисто остановлены." -ForegroundColor Green
}
