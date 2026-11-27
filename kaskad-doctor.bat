@echo off
rem Kaskad environment check: run this if a model misbehaves or before benching.
cd /d %~dp0
python src\kaskad-doctor.py
pause
