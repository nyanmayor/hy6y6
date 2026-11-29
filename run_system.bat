@echo off
title CardioGuard CDSS - Clinical Decision Support System
echo ========================================================
echo   Starting CardioGuard CDSS Local Web Server...
echo ========================================================
echo.

set PYTHON_EXE=C:\temp\pyembed\python.exe
if not exist "%PYTHON_EXE%" (
    set PYTHON_EXE=python
)

cd /d "%~dp0"
start "" http://localhost:8080/
"%PYTHON_EXE%" "%~dp0clinical_api_server.py" 8080

pause

