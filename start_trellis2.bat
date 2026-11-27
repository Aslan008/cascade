@echo off
chcp 65001 > nul
title TRELLIS 2 — 3D AI Generation (RTX 4060 Optimized)
echo =========================================================================
echo    TRELLIS 2: Генератор 3D Моделей (Microsoft Research / O-Voxel)
echo    Оптимизировано для NVIDIA GeForce RTX 4060 (8GB VRAM)
echo =========================================================================
echo.
cd /d "D:\TRELLIS2\run-browser"
call run-gradio.bat
pause
