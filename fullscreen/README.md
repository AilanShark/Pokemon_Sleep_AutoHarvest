# Pokémon Sleep AutoHarvest（全螢幕橫向版）

[English](README.en.md)

在 Windows 上透過 ADB 操作 MuMu 模擬器裡的 Pokémon Sleep，自動巡視營地、點擊幫忙與糖果氣泡、回收樹果與食材，並處理食材包包已滿、社群研究、卡比獸評價提升與常見錯誤視窗。

> 本專案是個人開發的非官方工具，與任天堂、Creatures、GAME FREAK、The Pokémon Company、SELECT BUTTON 沒有任何關係，也不是官方合作專案。使用自動化工具可能違反遊戲的服務條款，請自行判斷並承擔風險。

## 和直立視窗版的差別

這個 `fullscreen/` 資料夾是與儲存庫根目錄「直立視窗版」平行的獨立版本，兩者互不依賴。

| 項目 | 直立視窗版（儲存庫根目錄） | 全螢幕橫向版（本資料夾） |
|---|---|---|
| 遊戲畫面 | MuMu 直立視窗（1440×3440）或實體手機 | MuMu 遊戲顯示器 16:10 橫向全畫面 |
| 巡場 | 每循環 3 圈，上、右、下、左 | 只上下移動，每循環 4 圈 |
| 設定方式 | 手動編輯 `devices.json`、執行 `patrol_guard.py init` | 首次設定精靈自動偵測並寫入 |
| 啟動方式 | `start.cmd`、`控制台.cmd` | `控制台.ps1`、`start.ps1` |
| 監督與自動復原 | 連續最多 3 次 Reset | 程式錯誤固定 30 秒後續作，監督程序不限次數重新啟動 |
| 社群研究 | 每次啟動後累積 3 小時執行一次 | 臺灣時間 00、04、08、12、16、20 時固定時段 |
| 食材出售 | 核對完整庫存後，每個滿包事件出售 11 個一次 | 每次受阻出售 11 個，支援超額容量 `X/Y` |
| 控制台 | 單一畫面顯示全部資訊 | 主畫面只顯示狀態，詳細資訊另開視窗 |

## 功能

- 上下巡場：動態找出遊戲顯示器、核對預設鏡頭與邊界，每循環 4 圈後自動接續下一循環。
- 幫忙與糖果氣泡：確認所屬幫手後點擊身體；幫忙後在幫手身下水平雙列連點，主技能後等畫面穩定再補發。
- 掉落物：連點後逐一辨識並單點補收殘留的樹果與食材。
- 食材包包：確認食材收不進去或主技能因滿包受阻時，選持有數最多且不是美味尾巴的食材，每次出售 11 個；保留交易紀錄，結果不明時查帳、不重送。
- 社群研究：固定時段自動領取已有的研究報酬。
- 已知事件：卡比獸評價提升、提示視窗、連線錯誤、回標題錯誤（含 001100 登入衝突保護）、遊戲閃退或卡住後重新開啟。
- 安全：疑似人工操作時固定等待 120 秒不觸控；按 P 暫停不會自動恢復；同一台電腦只允許一套程式控制模擬器。
- 控制台：主畫面只顯示目前狀態，選 D 另開詳細資訊視窗（PID、裝置、版本、巡場進度、最近出售、社群研究等）。

完整行為規則見 [AGENTS.md](AGENTS.md)。

## 支援環境

| 項目 | 需求 |
|---|---|
| 作業系統 | Windows 10 或 Windows 11（開發與驗證於 Windows 11） |
| PowerShell | Windows PowerShell 5.1（Windows 內建） |
| Python | Python 3.12，安裝時勾選 py launcher |
| Python 套件 | opencv-python、numpy、Pillow（見 `requirements.txt`） |
| 文字辨識 | Windows OCR 繁體中文（設定 → 時間與語言 → 語言與地區 → 中文（台灣）→ 光學字元辨識） |
| 模擬器 | MuMu Player（開啟 Root 與 ADB），遊戲在 16:10 橫向的遊戲顯示器 |
| 遊戲 | Pokémon Sleep 繁體中文介面（驗證於 3.10.0） |
| ADB | MuMu 內附的 adb.exe 或 Android platform-tools（本專案不附） |

其他模擬器、實體手機、其他語言介面、其他長寬比都沒有驗證，程式的啟動檢查可能會拒絕執行。

## 下載與安裝

1. 下載本專案：在 GitHub 儲存庫頁面按 **Code → Download ZIP**，解壓後使用其中的 `fullscreen` 資料夾（可以搬到任何位置，例如 `D:\PMSleep\fullscreen`）。若 Releases 頁面提供全螢幕版專用的 ZIP，也可以直接下載它。
2. 安裝 Python 3.12（勾選「Add python.exe to PATH」與 py launcher）。
3. 在 Windows 設定中加入「中文（台灣）」語言並安裝「光學字元辨識」。
4. 開啟 MuMu，啟用 Root 與 ADB，安裝 Pokémon Sleep 並登入。

詳細步驟見 [docs/使用指南.md](docs/使用指南.md)。

## 第一次啟動

1. 在 `fullscreen` 資料夾的空白處按住 Shift 加右鍵，選「在終端機中開啟」，執行：

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   首次設定精靈會檢查 Python、套件與 OCR，找到 adb.exe，列出可用的模擬器讓你選擇，最後寫入 `patrol_data\config\devices.json`。精靈只做唯讀檢查，不會點擊遊戲畫面。
2. 建立捷徑（之後雙擊即可）：

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\make_shortcuts.ps1
   ```

3. 在模擬器中開啟遊戲並停在營地，雙擊「開啟控制台」，選 **1** 背景啟動。

選 **D** 可以看詳細資訊，選 **3** 暫停或繼續，選 **4** 正常停止。

## 文件

- [docs/使用指南.md](docs/使用指南.md)：安裝、ADB、首次設定、控制台、狀態說明、功能、疑難排解、在其他電腦測試。
- [SKILL.md](SKILL.md)（[English](SKILL.en.md)）：給 AI 代理使用的程式說明。
- [AGENTS.md](AGENTS.md)：程式運行與開發規則。
- [CHANGELOG.md](CHANGELOG.md)：版本紀錄。
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：第三方套件與遊戲素材聲明。

## 授權

本資料夾的程式碼與文件以 [MIT License](LICENSE) 授權（Copyright (c) 2026 AilanShark）。

`images\`、`data\` 與 `patrol_data\datasets\` 中的遊戲畫面截圖、圖示與名稱屬於其權利人，不適用 MIT 授權，只為了讓程式能辨識遊戲畫面而提供。詳見 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 已知限制

- 只驗證過 MuMu 模擬器、16:10 橫向、繁體中文介面；遊戲改版後介面或素材可能需要重新校準。
- 部分鏡頭校正（防回彈目標鏡頭）只對特定環境有效，其他環境會自動改用預設鏡頭。
- 一次只能操作一台模擬器；同一台電腦不能同時執行兩套本程式。
- 本專案不包含自動料理、換隊、每日好禮與睡眠相關功能。
- 長時間連續運行需要在你的環境自行驗證。
