# 在專案資料夾建立可直接雙擊的捷徑：
#   首次設定.lnk        → setup.ps1（第一次使用：檢查環境、選擇 ADB 與模擬器裝置）
#   開啟控制台.lnk      → 控制台.ps1（背景啟動、暫停、停止、詳細資訊、看紀錄）
#   前景啟動巡場.lnk    → start.ps1（前景視窗，P 暫停、Q 停止）
# 捷徑以 powershell.exe -NoProfile -ExecutionPolicy Bypass -File 執行，Bypass 只對那一次啟動有效；
# 本腳本只建立這三個捷徑，不修改系統執行原則或任何其他設定。
# 第一次（或搬移專案資料夾後）在 PowerShell 執行一次：
#   powershell -NoProfile -ExecutionPolicy Bypass -File "專案資料夾\scripts\make_shortcuts.ps1"
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$powershell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$shell = New-Object -ComObject WScript.Shell

$items = @(
    @{ Name = '首次設定.lnk'; Script = 'setup.ps1'; Description = 'Pokémon Sleep AutoHarvest 首次設定（環境檢查、選擇裝置）' },
    @{ Name = '開啟控制台.lnk'; Script = '控制台.ps1'; Description = 'Pokémon Sleep AutoHarvest 控制台（背景啟動、暫停、停止、詳細資訊）' },
    @{ Name = '前景啟動巡場.lnk'; Script = 'start.ps1'; Description = 'Pokémon Sleep AutoHarvest 自動巡場（前景視窗）' }
)
foreach ($item in $items) {
    $script = Join-Path $root $item.Script
    if (-not (Test-Path -LiteralPath $script)) { throw "找不到 $script" }
    $path = Join-Path $root $item.Name
    $link = $shell.CreateShortcut($path)
    $link.TargetPath = $powershell
    $link.Arguments = '-NoProfile -ExecutionPolicy Bypass -File "' + $script + '"'
    $link.WorkingDirectory = $root
    $link.IconLocation = "$powershell,0"
    $link.Description = $item.Description
    $link.Save()
    Write-Host "已建立 $path"
}
Write-Host '捷徑內含本機的完整路徑：搬移專案資料夾後請重新執行本腳本。*.lnk 已列入 .gitignore，不會上傳。'
