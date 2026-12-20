# Pokémon Sleep AutoHarvest（全螢幕橫向版）

[English](fullscreen/README.en.md)

在 Windows 上透過 ADB 操作 MuMu 模擬器裡的 Pokémon Sleep，自動巡視營地、點擊幫忙與糖果氣泡、回收樹果與食材，並處理食材包包已滿、社群研究、卡比獸評價提升與常見錯誤視窗。正式運行不需要 AI 代理或額外排程。

> 本專案是個人開發的非官方工具，與任天堂、Creatures、GAME FREAK、The Pokémon Company、SELECT BUTTON 沒有任何關係，也不是官方合作專案。使用自動化工具可能違反遊戲的服務條款，請自行判斷並承擔風險。

## 本文件適用範圍

僅適用於 `fullscreen/` 的 **v1.0.0 橫向版**（程式基準 `v35e06`）。直立版有獨立的 [portrait 分支](https://github.com/AilanShark/Pokemon_Sleep_AutoHarvest/tree/portrait)，請勿混用兩版的腳本、設定或紀錄。

## 和直立視窗版的差別

**要使用橫向版？** 請看 [橫向版 README](fullscreen/README.md)，或到 [v1.0.0 Release](https://github.com/AilanShark/Pokemon_Sleep_AutoHarvest/releases/tag/fullscreen-v1.0.0) 下載橫向版專用 ZIP。兩版各自獨立，請勿混用啟動腳本、裝置設定或執行紀錄。

| 項目 | [直立視窗版（Portrait）](https://github.com/AilanShark/Pokemon_Sleep_AutoHarvest/tree/portrait) | [全螢幕橫向版（Landscape）](fullscreen/README.md) |
|---|---|---|
| 遊戲畫面 | MuMu 直立視窗（驗證環境 1440×3440）或實體手機 | MuMu 內獨立的 16:10 橫向遊戲顯示器 |
| 巡場 | 每循環 3 圈，順時針「上 → 右 → 下 → 左」 | 每循環 4 圈，只沿垂直軸移動：「中 → 上 → 中 → 下 → 中」，回到中心並核對才計一圈 |
| 鏡頭 | 縮至最遠，從左下角開始 | 依當前營地校正倍率，不固定縮至最遠 |
| 首次設定 | 手動編輯 `devices.json`，使用 `patrol_guard.py init` | 執行 `setup.ps1`，在精靈中選擇 MuMu 實例 |
| 啟動 | `start.cmd`、`控制台.cmd` | `start.ps1`、`控制台.ps1` |
| 異常復原 | 監督程序連續最多 3 次 Reset | 一般程式異常冷卻 30 秒；疑似人工操作停手 120 秒；安全複查另有退避規則 |
| 社群研究 | 每次啟動後累積 3 小時有效巡場，於完成巡場後執行一次 | 臺灣時間每日 00、04、08、12、16、20 時到期，在安全空檔處理 |
| 食材出售 | 核對完整庫存；同一滿包事件出售 11 個一次 | 確認食材因滿額或超額受阻才出售；每筆 11 個，讀取實際容量 `X/Y` |
| 控制台 | 單頁顯示狀態與資訊 | 主畫面顯示狀態，按 **D** 另開詳細資訊，按 **L** 看即時紀錄 |

## 橫向版發布狀況

- 公開版本：**v1.0.0**，程式基準 `2026-12-19-fullscreen-v35e06`。
- 發布驗證：已完成 1,070 項離線測試；萌綠之島有實機運行紀錄。其他島嶼的辨識素材，不等於已通過相同的橫向巡場驗收。詳見 [版本紀錄](fullscreen/CHANGELOG.md)。
- GitHub 上的說明已更新；原版 Release ZIP 保留發布時的檔案內容。

## 橫向版功能與操作規則

- 上下巡場：依當前營地校正鏡頭並核對邊界；每循環 4 圈，完成後自動接續。
- 幫忙、糖果與掉落物：辨識氣泡所屬幫手後點身體，不直接點氣泡；幫忙後以核對通過的座標做水平雙列補收，殘留掉落用新畫面逐一處理。主技能使畫面變動時先等待與重定位；糖果氣泡本身不觸發雙列連點。被介面遮住或無法可靠定位時延期，不盲點。
- 食材包包：只在食材因滿額或超額而收不進去，或有主技能受阻的明確提示時出售。容量讀取 X/Y，不固定為 800；每筆 11 個，排除美味尾巴且核對待售數量及差額。交易不明就查帳，不重送。
- 社群研究：臺灣時間每日 00、04、08、12、16、20 時到期，安全時補最近一個時段。只領取已有的報酬，不管理好友；已記錄回執不重領。符合條件時可關閉已領取的食材券 S 清單，不會消耗食材券。
- 異常復原：處理已知通知、連線錯誤、卡比獸評價提升與遊戲閃退。一般程式異常或卡死由監督程序按 30 秒冷卻續作，疑似人工操作固定停手 120 秒，安全或指紋複查依 60／120／180 秒退避。單一階段重試仍有上限；使用者暫停與停止不會被自動解除。
- 安全：只操作首次設定選定的 MuMu；觸控前確認新畫面與禁點區，同一台電腦一次只允許一套程式控制模擬器。
- 控制台：主畫面只顯示目前狀態，選 D 另開詳細資訊視窗（PID、裝置、版本、巡場進度、最近出售、社群研究等）。

### 營地巡場

- **每循環 4 圈，只沿垂直軸移動。** 以營地中心為起點與每圈的計數點：中心 → 上緣 → 中心 → 下緣 → 中心。從上緣看，連續路徑就是「上 → 中 → 下 → 中 → 上」。初始定位不計圈；回到中心並完成該站核對才計一圈。
- **鏡頭依當前營地校正，不固定拉到最遠。** 有適用且核對通過的防回彈倍率時才使用；否則核對預設鏡頭，或以目前畫面建立可用的局部視角。遇到技能改變倍率或畫面回彈，先等畫面穩定再重新定位；端點無法確認就不計圈。
- **例如：** 萌綠之島在已實測的環境可用預設倍率完成垂直巡場，不需例行縮放；灰褐洞窟在有對應校正的環境，可使用防回彈目標倍率。

**島嶼實測：** 橫向版已有萌綠之島的實機測試紀錄。套件內也有其他島嶼的辨識素材，但有素材或通過離線辨識，不代表該島的橫向巡場、收穫與鏡頭校正都已通過實機驗收。

安全與操作規則見 [AGENTS.md](fullscreen/AGENTS.md)；定點路線與圈數以 [橫向巡場實作](fullscreen/tools/sleep_station_route.py) 為準。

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

1. 下載本專案：優先使用 [橫向版 v1.0.0 專用 ZIP](https://github.com/AilanShark/Pokemon_Sleep_AutoHarvest/releases/tag/fullscreen-v1.0.0)。若用 GitHub 的 **Code → Download ZIP**，解壓後只使用 `fullscreen/`（例如搬到 `D:\PMSleep\fullscreen`）；根目錄的啟動腳本屬於直立版。
2. 安裝 Python 3.12（勾選「Add python.exe to PATH」與 py launcher）。
3. 在 Windows 設定中加入「中文（台灣）」語言並安裝「光學字元辨識」。
4. 開啟 MuMu，啟用 Root 與 ADB，安裝 Pokémon Sleep 並登入。

詳細步驟見 [docs/使用指南.md](fullscreen/docs/使用指南.md)。

## 第一次啟動

1. 在 `fullscreen` 資料夾的空白處按住 Shift 加右鍵，選「在終端機中開啟」，執行：

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   首次設定讀取使用者選定的 MuMu 資訊並寫入本資料夾的設定與初始狀態；尚未連線時可經同意建立 ADB 連線。不會啟動遊戲或觸控；`--check` 只查環境和現有設定。
2. 建立捷徑（之後雙擊即可）：

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\make_shortcuts.ps1
   ```

3. 在模擬器中開啟遊戲並停在營地，雙擊「開啟控制台」，選 **1** 背景啟動。

選 **D** 查看詳細資訊、**L** 查看即時紀錄、**3** 暫停／繼續、**4** 正常停止。要換裝置或重做設定，先停止再選 **S**。

## 文件

- [docs/使用指南.md](fullscreen/docs/使用指南.md)：安裝、ADB、首次設定、控制台、狀態說明、功能、疑難排解、在其他電腦測試。
- [SKILL.md](fullscreen/SKILL.md)（[English](fullscreen/SKILL.en.md)）：給 AI 代理使用的程式說明。
- [AGENTS.md](fullscreen/AGENTS.md)：程式運行與開發規則。
- [CHANGELOG.md](fullscreen/CHANGELOG.md)：版本紀錄。
- [THIRD_PARTY_NOTICES.md](fullscreen/THIRD_PARTY_NOTICES.md)：第三方套件與遊戲素材聲明。

## 授權

本資料夾的程式碼與文件以 [MIT License](fullscreen/LICENSE) 授權（Copyright (c) 2026 AilanShark）。

`images\`、`data\` 與 `patrol_data\datasets\` 中的遊戲畫面截圖、圖示與名稱屬於其權利人，不適用 MIT 授權，只為了讓程式能辨識遊戲畫面而提供。詳見 [THIRD_PARTY_NOTICES.md](fullscreen/THIRD_PARTY_NOTICES.md)。

## 已知限制

- 只驗證過 MuMu 模擬器、16:10 橫向、繁體中文介面；遊戲改版後介面或素材可能需要重新校準。
- 防回彈目標倍率只適用於有對應校正的環境；無法可靠確認鏡頭或端點時，不強行巡場或計圈。
- 一次只能操作一台模擬器；同一台電腦不能同時執行兩套本程式。
- 不會自動料理、換隊、換島、領每日好禮、使用道具、消費或執行睡眠測量／研究；這些仍由玩家處理。
- 長時間連續運行需要在你的環境自行驗證。
