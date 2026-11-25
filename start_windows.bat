@echo off
rem Starts the LiverNoduleRadiomics app in the browser. Close this window to stop the app.
setlocal EnableExtensions
title LiverNoduleRadiomics
cd /d "%~dp0"
call "%~dp0scripts\find_conda.bat" || goto :failed
call "%CONDA_BAT%" activate livernoduleclf
if errorlevel 1 (
    echo The environment "livernoduleclf" was not found. Run install_windows.bat first.
    goto :failed
)
livernoduleclf app %*

:failed
if not defined CI pause
