@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
title Pokemon Sleep - Harvest
set "PYTHONUTF8=1"
echo Pokemon Sleep v14 - default target: MuMu instance 4, 127.0.0.1:16512 (backup 127.0.0.1:5563); --device phone for the USB phone
echo Windowless background start: start_background.cmd
echo P = Pause / Resume    Q or Ctrl+C = Stop
echo Reset watchdog: tools\sleep_supervisor.py (no AI needed)
py -3.12 -u "%~dp0tools\sleep_supervisor.py" %*
set "SLEEP_EXIT=%errorlevel%"
popd
if not "%SLEEP_EXIT%"=="0" pause
exit /b %SLEEP_EXIT%
