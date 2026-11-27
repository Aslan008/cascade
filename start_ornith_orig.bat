@echo off
chcp 65001 > nul
title Ornith-1.5-35B TurboQuant ORIGINAL
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_ornith_all_in_one.ps1"
pause
