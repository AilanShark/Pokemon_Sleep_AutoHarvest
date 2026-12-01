# Pokémon Sleep v14 (2026-11-28): start the supervisor as an independent,
# windowless background process (Windows WMI), so it keeps running after the
# launching console or remote session ends and never opens a window on the
# user's desktop. stdin is NUL, so a final safety stop ends the program
# (exit 2) instead of waiting for a P key nobody can press.
# Stop:  stop_background.cmd   Pause/resume:  pause_resume_background.cmd
param([string[]]$ExtraArgs = @())
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)  # scripts\ -> project root
$control = Join-Path $root 'patrol_data\control'
New-Item -ItemType Directory -Force $control | Out-Null
$stop = Join-Path $control 'STOP'
if (Test-Path -LiteralPath $stop) {
    $text = Get-Content -LiteralPath $stop -Raw -ErrorAction SilentlyContinue
    if ($text -match 'stop_background') { Remove-Item -LiteralPath $stop -Force }
    else { Write-Output "patrol_data\control\STOP 存在（非本工具建立），不啟動。"; exit 2 }
}
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='py.exe' OR Name='pythonw.exe'" |
    Where-Object { $_.CommandLine -match 'sleep_supervisor\.py|sleep_cmd\.py' }
if ($running) {
    Write-Output ("已有自動化程序在執行（PID " + (($running | ForEach-Object ProcessId) -join ', ') + "），不重複啟動。")
    exit 0
}
$py = (Get-Command py.exe -ErrorAction Stop).Source
$log = Join-Path $root 'patrol_data\state\background_console.log'
$args2 = ($ExtraArgs | ForEach-Object { '"' + $_ + '"' }) -join ' '
$cmdline = "cmd.exe /d /c set PYTHONUTF8=1&& set PMS_BACKGROUND=1&& `"$py`" -3.12 -u `"$root\tools\sleep_supervisor.py`" $args2 < NUL >> `"$log`" 2>&1"
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmdline; CurrentDirectory = $root; ProcessStartupInformation = $startup }
if ($result.ReturnValue -ne 0) { Write-Output "WMI 建立程序失敗（$($result.ReturnValue)）"; exit 1 }
Write-Output "已在背景啟動（cmd PID $($result.ProcessId)），主控台輸出：$log"
