@echo off
chcp 65001 > nul
title TERNARY-BONSAI-2.5-27B MAX SPEED ENGINE (PURE VRAM)
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_bonsai25_max_speed.ps1" %*
pause
