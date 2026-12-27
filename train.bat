@echo off
rem One command to train KairosFM on an NVIDIA GPU under Windows: train.bat [-Name NAME] [-BatchSize auto|N] [-Check]; -Name is optional (derived from the args when omitted)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0train.ps1" %*
exit /b %ERRORLEVEL%
