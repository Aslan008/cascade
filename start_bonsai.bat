@echo off
chcp 65001 > nul
title TERNARY-BONSAI-27B TURBO + DSPARK (35.4 T/S CHAMPION)
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_bonsai_turbo_dspark.ps1"
pause
