@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -B -X utf8 -m scripts.ae708_visibility.server %*
if errorlevel 1 pause
endlocal
