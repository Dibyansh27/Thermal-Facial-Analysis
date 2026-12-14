@echo off
REM ============================================================
REM  STEP 1 - Live capture from the Seek Thermal camera.
REM  Plug in the camera, then double-click this file.
REM  In the window: press 'c' to capture, 'q' to quit.
REM ============================================================
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" 1_capture_seek.py
echo.
echo (Capture window closed.)
pause
