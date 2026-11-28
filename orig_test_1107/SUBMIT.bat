@echo off
rem Double-click after putting the official test data (zip or csv) into the tests folder.
rem Writes two checked submission files into submissions\<date_time>\.
title AICUP 2026 Go - make submission
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" -Task submit %*
echo.
echo Done (exit code %errorlevel%). Full log: logs folder.
pause
