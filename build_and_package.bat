@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Materials Screening Studio v3.0 - Build
echo ======================================================================
echo   Materials Screening Studio v3.0  -  automatic build ^& installer
echo ======================================================================
echo.

rem ------------------------------------------------------------------ [1/6]
echo [1/6] Looking for Python 3.10 - 3.12 (64-bit)...
set "PYEXE="
for %%V in (3.12 3.11 3.10) do if not defined PYEXE for /f "usebackq delims=" %%P in (`py -%%V -c "import sys;print(sys.executable)" 2^>nul`) do set "PYEXE=%%P"
if defined PYEXE goto python_ok
for %%D in (Python312 Python311 Python310) do if not defined PYEXE if exist "%LOCALAPPDATA%\Programs\Python\%%D\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\%%D\python.exe"
if defined PYEXE goto python_ok
rem "python" may be the Microsoft Store alias - only accept a real 3.10-3.12 interpreter
for /f "usebackq delims=" %%P in (`python -c "import sys;v=sys.version_info;print(sys.executable if v.major==3 and 10<=v.minor<=12 else '')" 2^>nul`) do set "PYEXE=%%P"
if defined PYEXE goto python_ok

set "PYINST="
if exist "%~dp0python-3.12.0-amd64.exe" set "PYINST=%~dp0python-3.12.0-amd64.exe"
if exist "%~dp0..\python-3.12.0-amd64.exe" set "PYINST=%~dp0..\python-3.12.0-amd64.exe"
if not defined PYINST goto no_python
echo     Python not found - installing the bundled Python 3.12 for the current user...
"%PYINST%" /passive InstallAllUsers=0 PrependPath=1 Include_launcher=1 Include_test=0
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PYEXE goto no_python

:python_ok
echo     Using: %PYEXE%
"%PYEXE%" --version

rem ------------------------------------------------------------------ [2/6]
echo.
echo [2/6] Preparing build environment (.build_venv)...
if exist ".build_venv\Scripts\python.exe" ".build_venv\Scripts\python.exe" -c "import sys" >nul 2>nul || rmdir /s /q ".build_venv"
if not exist ".build_venv\Scripts\python.exe" "%PYEXE%" -m venv .build_venv
if not exist ".build_venv\Scripts\python.exe" goto venv_fail
set "VPY=%~dp0.build_venv\Scripts\python.exe"

rem ------------------------------------------------------------------ [3/6]
echo.
echo [3/6] Installing dependencies (first time: ~2-3 GB download, 10-20 min)...
"%VPY%" -m pip install --upgrade pip setuptools wheel
"%VPY%" -m pip install -r requirements.txt
if errorlevel 1 goto pip_fail

rem ------------------------------------------------------------------ [4/6]
echo.
echo [4/6] Pre-downloading ML models so the installed app works offline...
"%VPY%" prefetch_models.py
if errorlevel 1 echo     [WARN] Model prefetch failed - the app will download the model on first use.

rem ------------------------------------------------------------------ [5/6]
echo.
echo [5/6] Building the standalone application with PyInstaller...
"%VPY%" -m PyInstaller --noconfirm --clean MaterialsScreeningStudio.spec
if errorlevel 1 goto pyinstaller_fail
if not exist "dist\MaterialsScreeningStudio\MaterialsScreeningStudio.exe" goto pyinstaller_fail

rem ------------------------------------------------------------------ [6/6]
echo.
echo [6/6] Compiling the Windows installer (Inno Setup 6)...
set "ISCC="
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if defined ISCC goto run_iscc
where winget >nul 2>nul
if errorlevel 1 goto no_iscc
echo     Inno Setup 6 not found - installing it with winget...
winget install --id JRSoftware.InnoSetup -e --silent --accept-package-agreements --accept-source-agreements
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC goto no_iscc

:run_iscc
"%ISCC%" installer.iss
if errorlevel 1 goto iscc_fail
echo.
echo [SUCCESS] Installer ready: installer_output\Setup_MaterialsScreeningStudio_v3.0.0.exe
goto done

:no_python
echo [ERROR] Python 3.10-3.12 was not found.
echo         Install Python 3.12 (tick "Add python.exe to PATH") or place python-3.12.0-amd64.exe
echo         next to this script, then run it again.
goto done

:venv_fail
echo [ERROR] Could not create the .build_venv virtual environment.
goto done

:pip_fail
echo [ERROR] Installing the dependencies failed - check your internet connection and run again.
goto done

:pyinstaller_fail
echo [ERROR] PyInstaller build failed - see the messages above.
goto done

:no_iscc
echo [WARNING] Inno Setup 6 is not available - no Setup.exe was created.
echo           The portable app is ready: dist\MaterialsScreeningStudio\MaterialsScreeningStudio.exe
echo           Install Inno Setup 6 from https://jrsoftware.org/isdl.php to build the installer.
goto done

:iscc_fail
echo [WARNING] Inno Setup compilation failed.
echo           The portable app is ready: dist\MaterialsScreeningStudio\MaterialsScreeningStudio.exe

:done
echo.
pause
endlocal
