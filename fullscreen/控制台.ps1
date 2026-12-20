# Pokémon Sleep 控制台入口（2026-12-01 起取代 控制台.cmd）
# 開啟方式（不修改系統執行原則）：
#   1. 雙擊專案資料夾裡的「開啟控制台.lnk」（第一次請先執行 scripts\make_shortcuts.ps1 建立，見下方）
#   2. 或在 PowerShell 執行（路徑可換成你的資料夾）：
#        powershell -NoProfile -ExecutionPolicy Bypass -File "專案資料夾\控制台.ps1"
# 注意：Windows 11 的右鍵「用 PowerShell 執行」不會略過執行原則；系統執行原則為預設值
# （Restricted）時，右鍵會因「這個系統已停用指令碼執行」一閃就關閉（2026-12-02 實測）。
# 只呼叫既有的背景啟動／STOP／PAUSE 機制，不改任何電源或模擬器設定。
try {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [Console]::OutputEncoding = $utf8
    [Console]::InputEncoding = $utf8
} catch {}
try {
    & (Join-Path $PSScriptRoot 'scripts\control_panel.ps1')
} catch {
    # 2026-12-02：任何未預期錯誤都停在畫面上，不再一閃就關閉。
    Write-Host ''
    Write-Host ("控制台發生錯誤：{0}" -f $_.Exception.Message) -ForegroundColor Red
    Write-Host ($_.InvocationInfo.PositionMessage) -ForegroundColor DarkGray
    try { Read-Host '按 Enter 關閉視窗' | Out-Null } catch {}
}
