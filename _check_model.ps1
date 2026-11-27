$path = "C:\Users\mshat\Downloads\Ternary-Bonsai-27B-Q2_0.gguf"
if (Test-Path $path) {
    $f = Get-Item $path
    $sizeGB = [math]::Round($f.Length / 1GB, 2)
    Write-Host "Size: $sizeGB GB"
    Write-Host "Path: $($f.FullName)"
} else {
    Write-Host "FILE NOT FOUND"
}

Write-Host "`n=== SYSTEM ==="
$cs = Get-CimInstance Win32_ComputerSystem
Write-Host "RAM (GB): $([math]::Round($cs.TotalPhysicalMemory / 1GB, 1))"
Write-Host "Model: $($cs.Manufacturer) $($cs.Model)"

Write-Host "`n=== GPU ==="
Get-CimInstance Win32_VideoController | ForEach-Object {
    $vram = if ($_.AdapterRAM) { [math]::Round($_.AdapterRAM / 1GB, 1) } else { 0 }
    Write-Host "GPU: $($_.Name)  VRAM(GB): $vram"
}

Write-Host "`n=== CPU ==="
$cpu = Get-CimInstance Win32_Processor
Write-Host "CPU: $($cpu.Name)"
Write-Host "Cores: $($cpu.NumberOfCores)  Logical: $($cpu.NumberOfLogicalProcessors)"