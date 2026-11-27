@echo off
chcp 65001 > nul
title ORNITH-1.5-35B DIRECT SERVER (PORT 8080, NO BRIDGE)
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_ornith_max_speed.ps1" -NoBridge
pause
