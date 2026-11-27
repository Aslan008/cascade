@echo off
chcp 65001 > nul
title ORNITH-1.5-35B CODING EDITION (PROMPT LOOKUP / N-GRAM ACCEL)
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_ornith_coding.ps1"
pause
