@echo off
chcp 65001 > nul
title TERNARY-BONSAI-2.5-27B + ELASTIC CONTEXT BRIDGE (PORT 8085)
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_bonsai25_bridge.ps1" %*
pause
