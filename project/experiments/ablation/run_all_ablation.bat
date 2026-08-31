@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

set PYTHON_EXE=D:\envs\dir\bert\python.exe
if not exist "%PYTHON_EXE%" set PYTHON_EXE=python
set LOG_DIR=%cd%\logs

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"

echo ============================================================
echo ChnSentiCorp BERT Ablation Experiments
echo Python: %PYTHON_EXE%
echo Logs: %LOG_DIR%
echo ============================================================

call :run_one 01_baseline model\01_baseline\train_01_baseline.py
call :run_one 02_maxlen64 model\02_maxlen64\train_02_maxlen64.py
call :run_one 03_mlp_head model\03_mlp_head\train_03_mlp_head.py
call :run_one 04_mlp_dropout model\04_mlp_dropout\train_04_mlp_dropout.py
call :run_one 05_improved_full model\05_improved_full\train_05_improved_full.py

echo ============================================================
echo Summarizing ablation results...
"%PYTHON_EXE%" summarize_ablation.py > "%LOG_DIR%\summary.log" 2> "%LOG_DIR%\summary.err.log"
if errorlevel 1 (
  echo Summary failed. Check "%LOG_DIR%\summary.err.log".
  exit /b 1
)

echo All ablation experiments finished.
echo Summary: results\ablation_chnsenticorp_summary.csv
exit /b 0

:run_one
set NAME=%~1
set SCRIPT=%~2
echo ------------------------------------------------------------
echo Running %NAME% ...
"%PYTHON_EXE%" "%SCRIPT%" > "%LOG_DIR%\%NAME%.log" 2> "%LOG_DIR%\%NAME%.err.log"
if errorlevel 1 (
  echo %NAME% failed. Check "%LOG_DIR%\%NAME%.err.log".
  exit /b 1
)
echo %NAME% finished.
exit /b 0
