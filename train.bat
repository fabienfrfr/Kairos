@echo off
rem One command to train KairosFM on an NVIDIA GPU under Windows: train.bat [-Name real_01] [-BatchSize auto|N] [-Check]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0train.ps1" %*
exit /b %ERRORLEVEL%
