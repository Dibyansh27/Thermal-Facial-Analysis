@echo off
REM ============================================================
REM  STEP 3 - Average each region over all the frames of a
REM  person -> more reliable numbers (region_AVERAGE.xlsx).
REM  Run this after 2_MAKE_EXCEL.
REM ============================================================
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" 3_average.py %*
echo.
pause
