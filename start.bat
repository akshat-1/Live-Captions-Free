@echo off
rem Live-Captions-Free quick start for Windows (double-click, or run from a terminal).
rem Runs start.ps1 without changing the system's script policy. Options: start.bat -Cpu -SetupOnly -NoOverlay
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
if errorlevel 1 pause
