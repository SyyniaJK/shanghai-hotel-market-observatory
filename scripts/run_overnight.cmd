@echo off
setlocal
cd /d "%~dp0.."

set "STUDY_LABEL=%~1"
if not defined STUDY_LABEL set "STUDY_LABEL=cross_section_2026_summer"
set "PYTHON_EXE=%CD%\.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
  echo [ERROR] Virtual environment Python not found: "%PYTHON_EXE%"
  echo Run: py -3.11 -m venv .venv
  exit /b 2
)

echo Study: %STUDY_LABEL%
echo Keep the computer connected to power and disable automatic sleep.
echo Re-run this same command after interruption to resume completed contexts.
"%PYTHON_EXE%" -m shanghai_hotel_data run-overnight --study-label "%STUDY_LABEL%"
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
  echo.
  echo [ATTENTION] Pipeline ended with exit code %EXIT_CODE%.
  echo See data\logs\ for the overnight log and quality report.
) else (
  echo.
  echo [OK] Collection, cleaning, database loading and quality checks passed.
)
exit /b %EXIT_CODE%
