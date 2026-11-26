@echo off
rem MiniMax H3 + pi-H3 NVFP4 for ComfyUI - Windows installer. Usage: install.cmd [InstallDir] [-SkipModels] [-ModelsDir D:\models]
setlocal
rem A PSModulePath inherited from PowerShell 7 breaks the module autoloading of Windows PowerShell 5.1.
set "PSModulePath="
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install\install.ps1" %*
exit /b %errorlevel%
