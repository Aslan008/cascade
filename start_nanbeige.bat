@echo off
chcp 65001 > nul
title NANBEIGE-4.2-3B MAX SPEED ENGINE (PURE VRAM)
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_nanbeige_max_speed.ps1" %*
pause
