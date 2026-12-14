@echo off
REM ============================================================
REM  STEP 2 - Turn the captures in thermal_output\ into Excel
REM  files with min / max / mean / SD per face region.
REM  Double-click this AFTER you have captured some frames.
REM ============================================================
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" 2_region_stats.py %*
echo.
pause
