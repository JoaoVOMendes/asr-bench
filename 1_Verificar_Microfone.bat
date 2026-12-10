@echo off
title Verificar Microfones - ASR Bench
cd /d "%~dp0"
echo ===================================================
echo [ASR Bench] Verificando Dispositivos de Microfone...
echo ===================================================
echo.
.\.venv\Scripts\python.exe asr_bench.py devices
echo.
pause
