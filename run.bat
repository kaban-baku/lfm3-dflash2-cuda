@echo off
rem Sets up the MSVC compiler (the CUDA kernels are built on first use) and runs a Python script.
rem   run.bat scripts\chat.py "question"    run.bat scripts\bench.py    run.bat scripts\server.py
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo vswhere.exe not found: install "Visual Studio Build Tools 2022" with the C++ workload & exit /b 1)
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (echo MSVC C++ tools not found & exit /b 1)
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
set DISTUTILS_USE_SDK=1
rem nvcc writes temporary files here (some setups cannot write to the system TEMP)
if not exist "%~dp0build\tmp" mkdir "%~dp0build\tmp"
set "TMP=%~dp0build\tmp"
set "TEMP=%~dp0build\tmp"
if exist "%~dp0.venv\Scripts\python.exe" (set "PY=%~dp0.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" -X utf8 %*
