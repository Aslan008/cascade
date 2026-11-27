@echo off
chcp 65001 > nul
title QWEN3.8-27B TURBOQUANT SLICED (CODE+RU+EN)
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_qwen38_sliced.ps1"
pause
