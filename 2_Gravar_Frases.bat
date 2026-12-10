@echo off
title Gravar Frases - ASR Bench
cd /d "%~dp0"
echo ===================================================
echo [ASR Bench] Iniciando Gravacao Interativa
echo ===================================================
echo.
echo Pressione ENTER para comecar a falar e ENTER para parar.
echo.
.\.venv\Scripts\python.exe asr_bench.py record
echo.
pause
