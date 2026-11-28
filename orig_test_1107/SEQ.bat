@echo off
rem Double-click to train the sequence model and score validation + official tests with it.
rem About 8-14 hours on the 5080. Safe to run again after a crash.
title AICUP 2026 Go - sequence model
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -Task seq %*
echo.
echo Done (exit code %errorlevel%). Full log: logs folder.
pause
