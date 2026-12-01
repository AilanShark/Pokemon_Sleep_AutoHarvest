# Pokémon Sleep v14: stop / pause-resume for the windowless background program.
#   -Action stop   : create patrol_data\control\STOP (normal stop; start_background removes it)
#   -Action pause  : toggle patrol_data\control\PAUSE (same as P; never resumed automatically)
param([ValidateSet('stop','pause')][string]$Action = 'stop')
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)  # scripts\ -> project root
$control = Join-Path $root 'patrol_data\control'
New-Item -ItemType Directory -Force $control | Out-Null
if ($Action -eq 'stop') {
    Set-Content -LiteralPath (Join-Path $control 'STOP') -Value ("stop_background " + (Get-Date -Format s)) -Encoding ascii
    Write-Output '已要求背景程式正常停止（patrol_data\control\STOP）。下次 start_background.cmd 會自動移除此檔。'
} else {
    $pause = Join-Path $control 'PAUSE'
    if (Test-Path -LiteralPath $pause) {
        Remove-Item -LiteralPath $pause -Force
        Write-Output '已移除 PAUSE，背景程式會重新核對畫面後繼續。'
    } else {
        Set-Content -LiteralPath $pause -Value ("pause_resume_background " + (Get-Date -Format s)) -Encoding ascii
        Write-Output '已暫停背景程式（PAUSE 檔）。再執行一次即繼續。'
    }
}
