@echo off
REM ============================================================
REM  Verify the whole setup is working (packages, Seek DLL,
REM  models, and whether the camera is connected).
REM  Double-click this first if anything goes wrong.
REM ============================================================
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" check_setup.py
echo.
pause
