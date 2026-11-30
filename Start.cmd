@echo off
setlocal
pushd "%~dp0" || exit /b 1
call "launch.cmd" start %*
set "PIPE_EXIT=%errorlevel%"
popd
if not "%PIPE_EXIT%"=="0" pause
exit /b %PIPE_EXIT%
