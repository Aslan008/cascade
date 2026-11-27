@echo off
chcp 65001 > nul
title TERNARY-BONSAI-2-27B PQ2_0 AGENT SERVER
cd /d "%~dp0"
powershell.exe -ExecutionPolicy Bypass -NoProfile -File ".\configs\run_bonsai2_agent.ps1"
pause
