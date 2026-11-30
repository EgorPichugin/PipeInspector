@echo off
setlocal
pushd "%~dp0" || exit /b 1
call "launch.cmd" install
set "PIPE_EXIT=%errorlevel%"
popd
pause
exit /b %PIPE_EXIT%
