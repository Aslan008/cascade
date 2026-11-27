param(
    [string]$OutFile = "C:\Users\mshat\Desktop\cascade\bench\results\monitor.csv",
    [string]$StopFlag = "C:\Users\mshat\Desktop\cascade\bench\results\stop.flag"
)
# 1 Hz logger: VRAM, GPU utilization, power draw, free system RAM.
# Stops when $StopFlag file appears (and removes the flag).
"time,vram_used_mib,gpu_util_pct,power_w,ram_free_mib" | Set-Content -Path $OutFile -Encoding utf8
while (-not (Test-Path $StopFlag)) {
    $g = (nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits) -replace '\s', ''
    $ram = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    Add-Content -Path $OutFile -Value "$(Get-Date -Format HH:mm:ss),$g,$ram"
    Start-Sleep -Seconds 1
}
Remove-Item $StopFlag -Force
