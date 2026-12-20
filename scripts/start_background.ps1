# Pokémon Sleep v14 (2026-11-28): start the supervisor as an independent,
# windowless background process (Windows WMI), so it keeps running after the
# launching console or remote session ends and never opens a window on the
# user's desktop. stdin is NUL, so the supervisor handles safety rechecks
# without requiring console input.
# Stop / pause-resume:  scripts\control_background.ps1 -Action stop|pause（或 控制台.ps1）
# 2026-12-01: the hidden child is scripts\run_background.ps1 (PowerShell) instead of
# `cmd.exe /d /c ... < NUL >> log 2>&1`; behaviour (env vars, NUL stdin, UTF-8 log) is unchanged.
param([string[]]$ExtraArgs = @(), [IO.FileStream]$ConsoleLease, [string]$ExpectedQ)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)  # scripts\ -> project root
$control = Join-Path $root 'patrol_data\control'
New-Item -ItemType Directory -Force $control | Out-Null
$lockDir = Join-Path $root 'patrol_data\locks'
New-Item -ItemType Directory -Force $lockDir | Out-Null
$gate = Join-Path $lockDir 'startup.lock'
$ownLease = $null
try {
if ($ConsoleLease) {
    if ($ConsoleLease.Name -ne $gate -or !$ConsoleLease.CanWrite -or $ExtraArgs.Count -or
        $ExpectedQ -cnotmatch '^(absent|[0-9a-f]{64})$') { throw '控制台啟動資訊不符。' }
} else {
    $ownLease = [IO.File]::Open($gate,'OpenOrCreate','ReadWrite','None')
}
$stop = Join-Path $control 'STOP'
if (Test-Path -LiteralPath $stop) {
    Write-Output "STOP 存在，請確認停止原因並手動解除後再啟動。"
    exit 2
}
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='py.exe' OR Name='pythonw.exe'" |
    Where-Object { $_.CommandLine -match 'sleep_supervisor\.py|sleep_cmd\.py' }
if ($running) {
    Write-Output ("已有自動化程序在執行（PID " + (($running | ForEach-Object ProcessId) -join ', ') + "），不重複啟動。")
    exit 0
}
# Open-source edition: never operate a device before the first-run setup has
# written this folder's own device profile (setup.ps1 / console option S).
$config = Join-Path $root 'patrol_data\config'
if (-not (Test-Path -LiteralPath (Join-Path $config 'setup_complete.json') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $config 'devices.json') -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $root 'patrol_data\state\runtime.json') -PathType Leaf)) {
    Write-Output '尚未完成首次設定，未啟動。請先執行 setup.ps1（或在控制台選 S）選擇要操作的裝置。'
    exit 2
}
$null = (Get-Command py.exe -ErrorAction Stop).Source
$log = Join-Path $root 'patrol_data\state\background_console.log'
# ZIP downloaded from GitHub: the OCR helper is run with RemoteSigned and would be refused
# while it carries the "downloaded from the internet" mark (see start.ps1).
$ocr = Join-Path $root 'tools\sleep_ocr.ps1'
if (Get-Item -LiteralPath $ocr -Stream Zone.Identifier -ErrorAction SilentlyContinue) {
    try { Unblock-File -LiteralPath $ocr; Write-Host '已解除 tools\sleep_ocr.ps1 的下載封鎖標記（遊戲提示 OCR 需要）。' } catch {}
}
$args2 = ($ExtraArgs | ForEach-Object { '"' + $_ + '"' }) -join ' '
if ($ConsoleLease) { $args2 = "--console-q=$ExpectedQ" }
$runner = Join-Path $root 'scripts\run_background.ps1'
$cmdline = "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$runner`" $args2"
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
if (Test-Path -LiteralPath $stop) { throw '收到新 STOP，取消建立背景工作。' }
if ($ConsoleLease) {
    $qPath = Join-Path $control 'USER_Q'
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $qHash = if (Test-Path -LiteralPath $qPath) { [BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($qPath))).Replace('-','').ToLowerInvariant() } else { 'absent' } }
    finally { $sha.Dispose() }
    if ($qHash -ne $ExpectedQ) { throw '收到新 Q，取消建立背景工作。' }
}
$result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmdline; CurrentDirectory = $root; ProcessStartupInformation = $startup }
if ($result.ReturnValue -ne 0) { Write-Output "WMI 建立程序失敗（$($result.ReturnValue)）"; exit 1 }
if ($ConsoleLease) { return [int]$result.ProcessId }
Write-Output "已建立背景程序（PowerShell PID $($result.ProcessId)），請從心跳核實巡場。紀錄 $log"
} finally { if ($ownLease) { $ownLease.Dispose() } }
