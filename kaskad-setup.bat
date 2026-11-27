@echo off
rem Kaskad setup wizard: drag & drop a .gguf file onto this .bat,
rem or double-click and paste the path when prompted.
cd /d %~dp0
python src\kaskad_setup.py %1
pause
