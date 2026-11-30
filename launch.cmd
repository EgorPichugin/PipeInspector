@echo off
setlocal
set "PYTHONUTF8=1"
set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto existing
where py.exe >nul 2>nul
if errorlevel 1 goto fallback
for %%V in (3.12 3.11 3.13 3.14 3) do (
    py -%%V -c "import sys; sys.exit(sys.version_info < (3,11) or sys.maxsize <= 2**32)" >nul 2>nul
    if not errorlevel 1 (
        set "PY_EXE=py"
        set "PY_ARG=-%%V"
        goto selected
    )
)
:fallback
where python.exe >nul 2>nul
if errorlevel 1 goto nopython
python -c "import sys; sys.exit(sys.version_info < (3,11) or sys.maxsize <= 2**32)" >nul 2>nul
if errorlevel 1 goto nopython
set "PY_EXE=python"
set "PY_ARG="
goto selected
:existing
set "PY_EXE=%VENV_PY%"
set "PY_ARG="
:selected
if /I "%~1"=="install" goto install
if /I not "%~1"=="start" exit /b 2
"%PY_EXE%" %PY_ARG% server.py --open %2 %3 %4
exit /b %errorlevel%
:install
echo PipeInspector - installing the local analysis environment.
if exist "%VENV_PY%" goto packages
"%PY_EXE%" %PY_ARG% -m venv .venv
if errorlevel 1 exit /b 1
:packages
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation failed. Check your internet connection and Python version.
    echo For the widest package support, use 64-bit Python 3.12 or 3.11.
    exit /b 1
)
echo Downloading and checking the two trained models...
"%VENV_PY%" engine.py --download-models
if errorlevel 1 (
    echo Model download failed. Check your connection and rerun Install_models.cmd.
    exit /b 1
)
echo Ready. Restart PipeInspector using Start.cmd.
exit /b 0
:nopython
echo 64-bit Python 3.11 or newer is required. Python 3.12 is recommended.
echo Install Python from https://www.python.org/downloads/windows/ and rerun.
exit /b 1
