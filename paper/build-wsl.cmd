@echo off
python "%~dp0build-wsl.py"
set "result=%errorlevel%"
if not "%result%"=="0" (
    echo Build failed. Check the messages above.
    pause
)
exit /b %result%
