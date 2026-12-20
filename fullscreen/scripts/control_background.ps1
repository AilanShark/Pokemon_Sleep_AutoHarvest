# Pokémon Sleep v14: stop / pause-resume for the windowless background program.
#   -Action stop   : create patrol_data\control\STOP (normal stop; preserve until user clears it)
#   -Action pause  : toggle patrol_data\control\PAUSE (same as P; never resumed automatically)
param([ValidateSet('stop','pause')][string]$Action = 'stop')
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)  # scripts\ -> project root
$control = Join-Path $root 'patrol_data\control'
New-Item -ItemType Directory -Force $control | Out-Null
# A maintenance check may release only its own marker. Ordinary console controls
# retain priority and can replace the validation stop or take over a pause.
$check = $env:PMS_PANEL_CHECK
if ($check) {
    $ErrorActionPreference = 'Stop'
    if ($check -cnotmatch '^[0-9a-f]{32}$') { throw '驗收識別無效' }
    . (Join-Path $PSScriptRoot 'console_start.ps1')
    $cutoff = [DateTime]::UtcNow.ToFileTimeUtc()
    if ([PmsStop]::Read((Join-Path $control 'USER_Q'),$cutoff,'','') -cne $env:PMS_PANEL_Q -or
        (Test-Path -LiteralPath (Join-Path $control 'USER_P')) -or (Test-Path -LiteralPath (Join-Path $control 'STOP'))) {
        throw '已收到其他停止或暫停要求，保留人工控制'
    }
    $pause = Join-Path $control 'PAUSE'
    $phase = $env:PMS_PANEL_ACTION
    $name = if ($Action -eq 'stop') { 'STOP' } else { 'PAUSE' }
    $path = Join-Path $control $name
    $payload = "panel_validation $check $name"
    $issuance = Join-Path $root "patrol_data\state\console_starts\$check-$name"
    $null = New-Item -ItemType Directory -Force (Split-Path -Parent $issuance)
    if ($phase -eq 'resume' -and $Action -eq 'pause') {
        $identity = [PmsStop]::Read($pause,$cutoff,'','')
        if ($identity -eq 'absent' -or $identity -cne $env:PMS_PANEL_EXPECTED_MARKER -or
            [IO.File]::ReadAllText($pause) -cne $payload) {
            throw '暫停標記已變更，保留現況'
        }
        $archive = Join-Path $control ("verified-" + $check + ".PAUSE")
        $null = [PmsStop]::Read($pause,$cutoff,$identity,$archive)
        Write-Output '已解除本次驗收建立的 PAUSE。'
        return
    }
    if ($phase -ne $Action -or (Test-Path -LiteralPath $pause)) { throw '驗收操作與目前狀態不符' }
    # Publish complete bytes, without replacing a concurrently created marker.
    $temp = Join-Path $control ([guid]::NewGuid().ToString('N') + '.tmp')
    try {
        [IO.File]::WriteAllText($temp,$payload,[Text.Encoding]::ASCII)
        $origin = [PmsStop]::Read($temp,[DateTime]::MaxValue.Ticks,'','')
        [IO.File]::WriteAllText("$issuance.id",(($origin -split '-')[0..1] -join '-'))
        [IO.File]::Move($temp,$path)
        $published = [PmsStop]::Read($path,[DateTime]::MaxValue.Ticks,'','')
        [IO.File]::WriteAllText("$issuance.token",$published)
    } finally { if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp } }
    Write-Output "已建立本次驗收的 $name。"
    return
}
if ($Action -eq 'stop') {
    # Preserve a distinct generation even for two requests in one clock tick.
    $request = "stop_background $([DateTimeOffset]::Now.ToString('o')) $([guid]::NewGuid().ToString('N'))"
    for ($i=0; ; $i++) {
        try { [IO.File]::WriteAllText((Join-Path $control 'STOP'),$request,[Text.Encoding]::ASCII); break }
        catch [IO.IOException] {
            if ($i -ge 30) { throw }
            Start-Sleep -Milliseconds 50
        }
    }
    Write-Output '已要求背景程式正常停止（patrol_data\control\STOP）。下次可從控制台選 1 啟動新循環。'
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
