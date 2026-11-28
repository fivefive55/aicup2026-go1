@echo off
rem Double-click to run: setup (venv, packages, data) + local validation.
rem Safe to run again after a crash: it resumes where it stopped.
title AICUP 2026 Go - local validation
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
echo.
echo Done (exit code %errorlevel%). Full log: logs folder.
pause
