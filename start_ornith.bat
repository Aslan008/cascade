@echo off
chcp 65001 > nul
title ORNITH-1.5-35B PACKED DRAM (52.4 t/s) + CDCL GATE
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_ornith_dram_packed.ps1"
pause
