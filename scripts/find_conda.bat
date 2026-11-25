@echo off
rem Sets CONDA_BAT to the conda command of an Anaconda, Miniconda or Miniforge installation. Fails when there is none.
set "CONDA_BAT="
for /f "delims=" %%i in ('where conda.bat 2^>nul') do if not defined CONDA_BAT set "CONDA_BAT=%%i"
for %%d in ("%CONDA%" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "C:\Miniconda" "C:\Anaconda3") do (
    if not defined CONDA_BAT if exist "%%~d\condabin\conda.bat" set "CONDA_BAT=%%~d\condabin\conda.bat"
)
if defined CONDA_BAT exit /b 0
echo.
echo Anaconda or Miniconda was not found on this computer.
echo Install Miniconda from https://www.anaconda.com/download/success with the default options, then run this file again.
exit /b 1
