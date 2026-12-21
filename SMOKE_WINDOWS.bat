@echo off
call "%~dp0RUN_WINDOWS.bat" smoke
if errorlevel 1 exit /b 1
pause
