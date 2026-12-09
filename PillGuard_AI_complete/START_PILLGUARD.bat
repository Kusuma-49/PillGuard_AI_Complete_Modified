@echo off
cd /d "%~dp0"
echo ==========================================
echo           PILLGUARD AI
echo ==========================================
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
python app.py
echo.
echo PillGuard AI stopped. Read the error above if startup failed.
pause
