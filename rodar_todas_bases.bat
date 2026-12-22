@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" run_batch.py
) else (
  python run_batch.py
)
set "hbnExitCode=%ERRORLEVEL%"
echo.
echo Execucao encerrada. Consulte resultados\execucao_lote.log
pause
exit /b %hbnExitCode%
