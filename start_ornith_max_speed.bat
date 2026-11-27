@echo off
chcp 65001 > nul
title ORNITH-1.5-35B MAX SPEED ENGINE (52.4+ t/s) + DEEP RECALL
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_ornith_max_speed.ps1"
pause
