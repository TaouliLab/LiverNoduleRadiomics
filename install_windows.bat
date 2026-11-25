@echo off
rem Installs LiverNoduleRadiomics on Windows. Double-click this file, or run it in a terminal.
rem It creates the Python environment "livernoduleclf", installs PyTorch (with GPU support when the computer has an
rem NVIDIA graphics card) and the tool, checks the result and puts a shortcut on the Desktop. It can be run again.
setlocal EnableExtensions
title LiverNoduleRadiomics: installation
cd /d "%~dp0"
set "ENV_NAME=livernoduleclf"
set "TORCH=torch==2.8.0 torchvision==0.23.0"
call "%~dp0scripts\find_conda.bat" || goto :failed

echo.
echo [1/4] Python environment "%ENV_NAME%"
call "%CONDA_BAT%" run -n %ENV_NAME% python --version >nul 2>nul
if errorlevel 1 call "%CONDA_BAT%" create -n %ENV_NAME% -c conda-forge --override-channels python=3.11 -y || goto :failed
call "%CONDA_BAT%" activate %ENV_NAME% || goto :failed
python -m pip install --upgrade pip setuptools wheel || goto :failed

echo.
echo [2/4] PyTorch
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
where nvidia-smi >nul 2>nul
if not errorlevel 1 set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
python -m pip install %TORCH% --index-url %TORCH_INDEX% || goto :failed
rem A PyTorch without GPU support from an earlier installation is replaced when there is an NVIDIA graphics card.
where nvidia-smi >nul 2>nul
if not errorlevel 1 (
    python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    if errorlevel 1 python -m pip install --force-reinstall --no-deps %TORCH% --index-url %TORCH_INDEX% || goto :failed
)

echo.
echo [3/4] LiverNoduleRadiomics
python -m pip install --find-links wheels -c constraints.txt -e . || goto :failed

echo.
echo [4/4] Check
livernoduleclf check || goto :failed
if not defined CI powershell -NoProfile -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop') + '\LiverNoduleRadiomics.lnk'); $s.TargetPath = '%~dp0start_windows.bat'; $s.WorkingDirectory = '%~dp0'; $s.Save()" >nul 2>nul

echo.
echo Installation finished. Start the app with start_windows.bat or with the shortcut "LiverNoduleRadiomics" on the Desktop.
if not defined CI pause
exit /b 0

:failed
echo.
echo The installation did not finish. The message above says what went wrong.
if not defined CI pause
exit /b 1
