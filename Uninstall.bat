@echo off
setlocal
title Neuropixels Viewer - uninstall
set "APPDIR=%~dp0"
set "APPDIR=%APPDIR:~0,-1%"
echo This removes Neuropixels Viewer: the program, its Python environment
echo and the shortcuts. Your recordings and Miniconda are not touched.
echo.
choice /c YN /m "Uninstall Neuropixels Viewer"
if errorlevel 2 exit /b 0
powershell -NoProfile -Command "foreach($d in @([Environment]::GetFolderPath('Desktop'),[Environment]::GetFolderPath('Programs'))){ Remove-Item -LiteralPath (Join-Path $d 'Neuropixels Viewer.lnk') -ErrorAction SilentlyContinue }"
echo Removing program files...
cd /d "%TEMP%"
start "" /min cmd /c "timeout /t 2 /nobreak >nul & rmdir /s /q "%APPDIR%""
echo Done.
timeout /t 2 >nul
exit /b 0
