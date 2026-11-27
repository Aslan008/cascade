@echo off
chcp 65001 > nul
title QWEN3.8-27B CODING EDITION (PROMPT LOOKUP / N-GRAM ACCEL)
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_qwen38_coding.ps1"
pause
