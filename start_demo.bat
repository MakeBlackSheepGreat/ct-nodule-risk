@echo off
setlocal
cd /d "%~dp0"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_demo.ps1"

echo.
echo Demo launcher finished. Close the backend and frontend PowerShell windows to stop the demo.
pause
