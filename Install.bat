@echo off
rem Re-run inside "cmd /k" so the window never closes before you can read it
if not "%~1"=="__inner" (
    cmd /k ""%~f0" __inner"
    exit /b
)
setlocal
title NPX viewer setup
set "SRC=%~dp0"
set "DEST=%LOCALAPPDATA%\NeuropixelsViewer"
set "ENVDIR=%DEST%\env"

echo ============================================
echo   Neuropixels Viewer - install from source
echo ============================================
echo.

if exist "%SRC%npx_viewer.py" goto :srcok
echo The program files were not found next to Install.bat.
echo Unzip the whole folder first, then run Install.bat from there.
goto :fail
:srcok

rem ---------- find Miniconda / Anaconda ----------
set "CONDA_ROOT="
if not defined CONDA_EXE goto :search
for %%I in ("%CONDA_EXE%\..\..") do set "CONDA_ROOT=%%~fI"
if exist "%CONDA_ROOT%\python.exe" goto :found
set "CONDA_ROOT="
:search
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "C:\miniconda3" "C:\anaconda3") do (
    if exist "%%~D\python.exe" (
        set "CONDA_ROOT=%%~D"
        goto :found
    )
)
for /f "delims=" %%P in ('where conda.bat 2^>nul') do (
    for %%I in ("%%~dpP..") do set "CONDA_ROOT=%%~fI"
    goto :found
)
echo Could not find Miniconda or Anaconda.
echo Run this installer from the "Anaconda Prompt (miniconda3)" instead:
echo     cd /d "%SRC%"
echo     Install.bat
goto :fail

:found
set "BASEPY=%CONDA_ROOT%\python.exe"
if exist "%BASEPY%" goto :pyok
echo No python.exe found in %CONDA_ROOT%
goto :fail
:pyok
echo Using Python from: %CONDA_ROOT%
"%BASEPY%" --version
echo.

rem ---------- remove an old environment (from a previous install) ----------
if not exist "%ENVDIR%" goto :noold
echo Removing the previous installation's environment...
rem close a viewer that is still running from this environment (it locks the files)
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($env:ENVDIR, [StringComparison]::OrdinalIgnoreCase) } | Stop-Process -Force -ErrorAction SilentlyContinue" >nul 2>&1
timeout /t 2 /nobreak >nul
rmdir /s /q "%ENVDIR%" 2>nul
if exist "%ENVDIR%" (timeout /t 3 /nobreak >nul & rmdir /s /q "%ENVDIR%" 2>nul)
if not exist "%ENVDIR%" goto :noold
echo Could not remove %ENVDIR%
echo Close Neuropixels Viewer if it is running, then run Install.bat again.
goto :fail
:noold
if not exist "%DEST%" mkdir "%DEST%"

rem ---------- environment ----------
echo [1/4] Creating the program's own Python environment...
set "PATH=%CONDA_ROOT%;%CONDA_ROOT%\Library\bin;%CONDA_ROOT%\Scripts;%PATH%"
"%BASEPY%" -m venv "%ENVDIR%"
if not exist "%ENVDIR%\Scripts\python.exe" goto :venvfail
echo.

rem ---------- packages (bundled wheels folder if present, otherwise from the internet) ----------
echo [2/4] Installing packages...
if not exist "%SRC%wheels" goto :online
"%ENVDIR%\Scripts\python.exe" -m pip install --no-index --find-links "%SRC%wheels" -r "%SRC%requirements.txt" --disable-pip-version-check
if errorlevel 1 goto :online
goto :checkpkgs
:online
echo.
echo Downloading the packages from the internet...
"%ENVDIR%\Scripts\python.exe" -m pip install -r "%SRC%requirements.txt" --disable-pip-version-check
if errorlevel 1 goto :pipfail
:checkpkgs
"%ENVDIR%\Scripts\python.exe" -c "import numpy, scipy, pyqtgraph, zmq, PySide6.QtWidgets; print('Packages OK')"
if errorlevel 1 goto :pipfail
echo.

rem ---------- program files ----------
echo [3/4] Copying program to %DEST%
for %%F in (npx_viewer.py npx_sorting.py npx_recorder.py npx_live.py npx_toothy.py npx_selftest.py npx_testdata.py version.py requirements.txt README.md Uninstall.bat "Neuropixels Viewer.bat") do copy /y "%SRC%%%~F" "%DEST%\" >nul
if not exist "%DEST%\assets" mkdir "%DEST%\assets"
copy /y "%SRC%assets\*" "%DEST%\assets\" >nul
copy /y "%SRC%assets\icon.ico" "%DEST%\npx_viewer.ico" >nul
> "%DEST%\install_info.txt" echo CONDA_ROOT=%CONDA_ROOT%
echo.

rem ---------- shortcuts ----------
echo [4/4] Creating Desktop and Start menu shortcuts...
powershell -NoProfile -ExecutionPolicy Bypass -Command "$w=New-Object -ComObject WScript.Shell; $a=Join-Path $env:LOCALAPPDATA 'NeuropixelsViewer'; foreach($d in @([Environment]::GetFolderPath('Desktop'),[Environment]::GetFolderPath('Programs'))){ $l=$w.CreateShortcut((Join-Path $d 'Neuropixels Viewer.lnk')); $l.TargetPath=(Join-Path $a 'Neuropixels Viewer.bat'); $l.WorkingDirectory=$a; $l.IconLocation=(Join-Path $a 'npx_viewer.ico'); $l.WindowStyle=7; $l.Description='Neuropixels Viewer'; $l.Save() }"
echo.
echo ============================================
echo   Done! Start "Neuropixels Viewer" from the
echo   Desktop or the Start menu. You can also drag
echo   a recording folder onto the Desktop icon.
echo ============================================
echo.
choice /c YN /m "Start Neuropixels Viewer now"
if errorlevel 2 goto :done
start "" "%DEST%\Neuropixels Viewer.bat"
:done
echo You can close this window.
exit /b 0

:venvfail
echo Could not create the Python environment from %BASEPY%
goto :fail
:pipfail
echo Installing the Python packages failed.
:fail
echo.
echo Installation did NOT finish. Take a screenshot of this window if you need help.
exit /b 1
