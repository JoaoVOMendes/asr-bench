@echo off
title Executar Benchmark - ASR Bench
cd /d "%~dp0"
echo ===================================================
echo [ASR Bench] Executando Motores e Calculando WER...
echo ===================================================
echo.
.\.venv\Scripts\python.exe asr_bench.py run
echo.
pause
