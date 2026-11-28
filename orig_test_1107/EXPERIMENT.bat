@echo off
rem Double-click to run the improvement experiments (about 6 hours on the 5080).
rem Each one is scored on the local validation set; a comparison table is printed at the end.
rem Safe to run again after a crash: training resumes and finished scores are skipped.
title AICUP 2026 Go - experiments
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -Task experiment %*
echo.
echo Done (exit code %errorlevel%). Full log: logs folder.
pause
