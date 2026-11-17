@echo off
setlocal
if not exist "%~dp0env\Scripts\pythonw.exe" (
    echo Neuropixels Viewer is not installed yet - run Install.bat first.
    pause
    exit /b 1
)
if exist "%~dp0install_info.txt" for /f "usebackq tokens=1,* delims==" %%A in ("%~dp0install_info.txt") do set "%%A=%%B"
if defined CONDA_ROOT set "PATH=%CONDA_ROOT%;%CONDA_ROOT%\Library\bin;%PATH%"
start "" "%~dp0env\Scripts\pythonw.exe" "%~dp0npx_viewer.py" %*
