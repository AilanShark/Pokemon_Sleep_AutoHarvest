# Pokémon Sleep 自動巡場收穫程式（Pokemon_Sleep_AutoHarvest）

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

## 直立視窗版使用說明

以下原有說明僅適用於**直立版**。使用橫向版請依 [fullscreen 文件](fullscreen/README.md) 操作。

在 Windows 上透過 **ADB** 操作 Android 模擬器（MuMu）或實體手機上的 Pokémon Sleep，自動完成**營地巡視、幫忙／糖果氣泡採集、樹果與食材回收**，並具備異常偵測與有限次數的自動復原。正式運作不需要任何 AI，只需要 Python 3.12、ADB 與本專案檔案。

> 對應程式版本 `2026-12-01-claude-v17x`、規則 `AGENTS.md` SPEC_VERSION 0.3。完整說明請見同目錄的 [`使用手冊.txt`](使用手冊.txt)（內容與本頁一致）。
>
> ⚠️ 本程式為個人製作的**非官方**自動化工具。使用前請自行評估遊戲服務條款與帳號風險，後果由使用者自行承擔。

---

## 目錄

1. [主要功能](#1-主要功能)
2. [檔案結構](#2-檔案結構)
3. [去敏化與本機設定提醒（重要）](#3-去敏化與本機設定提醒重要)
4. [環境需求與共通安裝步驟](#4-環境需求與共通安裝步驟)
5. [連接模擬器（MuMu）](#5-連接模擬器mumu預設操作目標)
6. [連接實體手機](#6-連接實體手機)
7. [啟動參數與日常操作](#7-啟動參數與日常操作)
8. [自訂化調整](#8-自訂化調整)
9. [已知使用限制與注意事項](#9-已知使用限制與注意事項)
10. [疑難排解](#10-疑難排解)

---

## 1. 主要功能

**營地巡場**
- 進入營地後先把鏡頭縮到最遠，再往左、往下找到地圖左下角作為起點。
- 每個循環固定巡場 3 圈，每圈順時針「上 → 右 → 下 → 左」。同一方向連續 2 次有效拖曳都確認畫面不再捲動才轉向；同一方向最多拖曳 24 次。
- 3 圈完成後立即進入下一個循環；每圈開始前不送任何輸入，先檢查鏡頭是否仍在最遠。

**幫手氣泡與糖果氣泡**
- 辨識幫忙氣泡與糖果氣泡，找出所屬幫手並點擊牠的**身體**（不是點氣泡）；點擊後再觀察 2～3 張畫面確認結果，同一氣泡最多嘗試 2 次。
- 幫忙氣泡確認觸發後，一定在該幫手身下做**水平連點**（間隔 0.15 秒、一般最多 10 點，看到掉落堆時最多加寬到 32 點），再以影像辨識逐一補收。發動主技能時改為等鏡頭穩定、周圍有掉落物才連點。糖果氣泡不連點。
- 被螢幕左右邊緣切到的氣泡只會調整鏡頭讓它完整入鏡，不直接點擊。

**樹果與食材回收**
- 以 `images/Berries`、`images/Ingredients` 圖示比對地上的掉落物，逐一點取並確認結果；部分被遮住的掉落物會用看得到的部分比對。
- MuMu 上，虛擬畫面看不到的原生畫面上下列也會掃描掉落物並直接點取。

**遊戲介面與異常處理**
- 卡比獸級別提升按 OK；誤開料理、露營組合、薰香、活動說明、午睡島等提示時，只按已辨識的關閉／取消／返回按鈕。
- 一般提示視窗依「OK → 關閉 → 取消」處理；含購買、鑽石、刪除、帳號、登入、引繼、出售、包包等字樣的視窗一律不點；「要移動到午睡島嗎？」一律按取消。
- 回到標題畫面會點標題進入營地；模擬器回到桌面會重開遊戲（每小時最多 3 次）；畫面 180 秒完全不動視為卡死，強制停止並重開（每小時最多 2 次）。
- 錯誤 001100 等回標題錯誤：同一輪最多按 OK 重試 2 次，失敗就停手 120 秒再重試。
- Google 帳號安全提示 → 自動暫停（建立 PAUSE 檔）；跳到 Play 商店 → 停止。
- 食材包包已滿（A：地面食材收不到；B：主技能受阻）→ 核對完整庫存後出售 11 個「持有量最多（至少 11 個）、且不是美味尾巴」的食材，同一事件只出售一次。
- 顯示「料理漂亮成功的機率提升量已達上限 70%」時記錄原因並結束。

**好友研究**：每次啟動後累積 3 小時有效巡場，於完成 3 圈回營時執行一次社群研究。

**人工操作偵測與長時間運行**
- 偵測到不是程式造成的鏡頭移動／縮放／頁面切換時，停止觸控固定等待 120 秒（最多 3 輪），確認穩定後回到營地並接續原進度。
- 局部或暫時性阻礙：停止觸控 120 秒後接續（60 分鐘內最多 3 次）；仍無法解除時封存未完成循環並從新循環開始（3 小時內最多 2 次）。
- Reset 監督程序（`tools/sleep_supervisor.py`）：程式要求 Reset、當掉或心跳 600 秒未更新時，只重新啟動自動化程式本身；Reset 前等待 60／120／180 秒，連續最多 3 次。
- 執行期間要求 Windows 不進入閒置睡眠（程式結束即取消，不修改電源設定）。

---

## 2. 檔案結構

```
控制台.cmd                  雙擊開啟控制台（背景啟動、暫停、停止、看紀錄、唯讀診斷）
start.cmd                   開一個 CMD 視窗執行（P 暫停／繼續、Q 停止）
requirements.txt            Python 套件
AGENTS.md                   專案規則與規格（啟動時核對 SPEC_VERSION 與結尾標記，執行中請勿修改）
使用手冊.txt / README.md    使用手冊
CMD使用說明.txt             各版本更新說明（控制台選項 8 開啟）
tools/
  sleep_supervisor.py       Reset 監督程序（start.cmd 與控制台都從這裡啟動）
  sleep_cmd.py              主程式：裝置核對、截圖、輸入、暫停／停止、自動續作
  sleep_loop.py             巡場引擎：三圈巡場、採集順序、補收、復原流程
  sleep_vision.py           影像辨識：HUD、地面、氣泡、幫手身體、掉落物、禁點區、島嶼判定
  sleep_events.py           提示視窗、選單、標題畫面辨識（含 Windows OCR）
  sleep_zoom.py             縮放與最遠視角確認
  sleep_hostzoom.py         MuMu 視窗 Ctrl＋滑鼠滾輪縮放
  sleep_display.py          模擬器原生畫面 ↔ 1220×2712 虛擬畫面對應
  sleep_adb_init.py         MuMu ADB 連線初始化（主埠／備援埠、身分核對）
  sleep_reconnect.py        斷線、其他 App 佔前景、遊戲閃退／卡死的復原
  sleep_manual.py           固定 120 秒人工操作等待
  sleep_sale.py, sleep_sale_flow.py  食材包包已滿時的庫存讀取與出售
  sleep_ocr.ps1             Windows 繁體中文 OCR（PowerShell 5.1）
  patrol_guard.py           共用工具（路徑、狀態檔、檔案鎖、ADB、規則檢查；init 指令）
  build_island_db.py        由島嶼全景圖重建島嶼背景資料庫
  dev_restart.py            開發用：停止舊版並以最新程式重啟
  log_stats.py, eval_sensitivity.py  開發用統計工具
scripts/                    控制台與背景啟動／暫停／停止腳本
data/                       名稱與圖示對照 CSV、全景圖清單 Research_Area_Panoramas.csv
images/                     樹果、食材、屬性圖示；Research Area/<島嶼>/ 各時段全景背景圖（運作必要）
圖示樣本/                   原始參考圖示（避讓設施、幫忙氣泡、糖果氣泡）
patrol_data/
  config/devices.json       裝置設定檔（mumu-4、poco-f6-usb）← 需依環境修改
  datasets/cmd_vision/      HUD、幫手、卡比獸、設施、氣泡、掉落物範本與 calibration.json
  datasets/island_db/       島嶼背景資料庫
  datasets/popups_and_events/control_labels/  按鈕範本
  datasets/user_20261121/   提示視窗與出售畫面的校準截圖（以 SHA-256 核對，請勿修改）
  datasets/bubbles/mumu_help_20261128/        模擬器幫忙圖示範本
  datasets/zoom_samples/    手機縮放校準截圖
  datasets/safe_zone_20261130/, login_zoom_20261201/  安全點擊範圍與登入縮放區參考圖
  （執行時自動建立、不上傳：state/、runs/、locks/、control/、code_snapshots/）
```

---

## 3. 去敏化與本機設定提醒（重要）

GitHub 上的版本已移除或替換作者的個人資訊，下載後請依自己的環境填入：

| 檔案／項目 | 上傳版本內容 | 你需要做的事 |
| --- | --- | --- |
| `devices.json` → `poco-f6-usb.adb_serial` | `YOUR_PHONE_SERIAL` | 僅供記錄；多台裝置時用 `start.cmd --serial 你的序號` |
| `devices.json` → `poco-f6-usb.adb_path` | `""` | 留空讓程式自動找 adb，或填入 adb.exe 路徑 |
| `devices.json` → `mumu-4.android_id` | `""`（停用身分核對） | 建議填入 `adb -s 127.0.0.1:你的埠 shell settings get secure android_id` 的結果 |
| `devices.json` → `mumu-4.adb_forbidden_serials` | `[]` | 選填：絕對不能被操作的其他模擬器序號 |
| `devices.json` → `mumu_uuid`、綁定證據、帳號資訊 | 已刪除 | 程式不需要 |
| `devices.json` → `mumu_vm`、`adb_serial`、`adb_backup_serials`、`model` | 作者的範例值 | 依自己的 MuMu 實例修改（見第 5 節） |
| `devices.json` → `account_key` | `main-account` | 不需修改 |
| `patrol_data/config/accounts.json`、`ui_map.*.json` | 不上傳 | 程式不需要 |
| `patrol_data/state/runtime.json` | 不上傳 | 第一次使用前執行 init（見第 4 節步驟 5） |
| `tools/patrol_guard.py` → `ADB`／`SERIAL` 預設值 | `C:\path\to\platform-tools\adb.exe`／`YOUR_DEVICE_SERIAL` | 主程式會自動尋找 adb 與裝置，通常不必改 |
| `tools/patrol_guard.py` → `ACCOUNT` | `main-account` | 不需修改 |
| `AGENTS.md`、`CMD使用說明.txt`、`tools/patrol_guard.md`、`圖示樣本/樣本說明.md` | 本機路徑、使用者名稱、裝置序號、模擬器 UUID 改為佔位符 | — |

未上傳：執行紀錄與截圖、狀態檔、備份、測試與測試截圖、開發交接紀錄、含作者中繼資料的 `data/date.xlsx`。作者電腦上的本機原始專案保留實際設定，不受上傳版本影響。

---

## 4. 環境需求與共通安裝步驟

**環境需求**
- Windows 10／11（使用 Windows 專用的鍵盤、視窗、電源 API 與 Windows OCR）
- Python 3.12，可用 `py -3.12` 執行（start.cmd 與控制台都用這個指令）
- `opencv-python>=4.9.0`、`numpy>=1.26.0`、`Pillow>=10.0.0`
- Windows PowerShell 5.1 與「中文（繁體，台灣）」OCR 語言元件
- ADB（Android platform-tools 或 MuMu 內附 adb.exe）
- 遊戲語言為**繁體中文**（提示視窗範本與 OCR 文字規則以繁中介面校準）
- 磁碟空間：長時間運行約每小時新增 0.9 GB 證據截圖；剩不到 10 GB 時啟動會提醒

**步驟 1：取得專案**

```powershell
git clone https://github.com/AilanShark/Pokemon_Sleep_AutoHarvest.git
```

若下載 ZIP，解壓後在專案資料夾執行一次，解除 Windows 對下載檔案的封鎖（否則 `sleep_ocr.ps1` 會被 RemoteSigned 擋下）：

```powershell
Get-ChildItem -Recurse | Unblock-File
```

**步驟 2：安裝 Python 套件**

```powershell
py -3.12 -m pip install -r requirements.txt
```

**步驟 3：確認繁體中文 OCR（系統管理員 PowerShell）**

```powershell
Get-WindowsCapability -Online | Where-Object Name -Like 'Language.OCR*zh-TW*'
```

State 不是 `Installed` 時，在「設定 → 時間與語言 → 語言與地區」新增「中文（繁體，台灣）」，或執行 `Add-WindowsCapability -Online -Name "Language.OCR~~~zh-TW~0.0.1.0"`。

**步驟 4：準備 ADB** — 程式依序尋找：`專案\platform-tools\adb.exe` → `devices.json` 的 `adb_path` → PATH 的 `adb` → `%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe` → `C:\platform-tools\adb.exe` → `%ProgramFiles%\Netease\MuMuPlayer\nx_main\adb.exe`。都找不到時顯示 `ADB_NOT_FOUND`。

**步驟 5：第一次使用前建立狀態檔（只需一次）**

```powershell
py -3.12 tools\patrol_guard.py init --session cmd --authorization "本機自動巡場"
```

看到 `"ok": true` 即完成；沒做這一步，啟動時會顯示 `Runtime absent; use init`。

---

## 5. 連接模擬器（MuMu）——預設操作目標

模擬器設定檔是 `devices.json` 的 `"mumu-4"`（start.cmd 與控制台預設 `--device mumu`）。作者環境：MuMu 執行個體 `MuMuPlayerGlobal-15.0-4`、型號 SM-A528B、解析度 1440×3440 直向、單一 Android 顯示器 0、ADB 主埠 `127.0.0.1:16512`、備援埠 `127.0.0.1:5563`。

1. **建立並設定 MuMu 實例**
   - 解析度設為 **1440×3440 直向**（尺寸不符會出現 `CAPTURE_INVALID`；其他解析度見第 8 節）。
   - 建議開啟 **Root**：雙指縮放以 `adb shell dd` 把觸控事件直接寫入 `/dev/input/eventX`，需要寫入觸控裝置的權限（作者的實例為開啟 Root）。
   - 安裝遊戲、登入、語言設為繁體中文、進入營地。
2. **修改 `devices.json` 的 `"mumu-4"`**
   - `adb_serial`：主埠，必須等於 `C:\Program Files\Netease\MuMuPlayer\vms\<mumu_vm>\configs\vm_config.json` 的 `host_port`，否則 `DEVICE_MISMATCH`（找不到該檔時略過核對）。MuMu 裝在別處時可加 `"mumu_vms_root": "你的 vms 資料夾"`。
   - `adb_backup_serials`：備援埠（可為 `[]`），必須由命令列含 `--vm <mumu_vm>` 的 MuMu 程序監聽。
   - `mumu_vm`：你的實例資料夾名稱。
   - `model`：`adb -s 127.0.0.1:你的埠 shell getprop ro.product.model` 的結果（填 `""` 則略過）。
   - `android_id`（選填）、`adb_forbidden_serials`（選填）、`adb_path`（MuMu 內附 adb 路徑）。
3. **確認連線**：`adb connect 127.0.0.1:16512` → `adb devices -l` 狀態為 `device`（`unauthorized` 需在模擬器內允許偵錯）。程式啟動時會自動 `adb start-server`、只對設定檔序號 `adb connect`，最多等 180 秒讓 Android 開機完成；不會 kill-server，也不會改用其他序號或其他模擬器。
4. **啟動**：開好 MuMu 與遊戲營地 → 雙擊 `控制台.cmd` → 按 1（新循環）或 2（接續上次）；或雙擊 `start.cmd`。第一次建議先 `start.cmd --diagnose`（或控制台按 9），看到「營地 True」再正式啟動。
5. **縮放方式（自動選擇）**：優先 Ctrl＋滑鼠滾輪（MuMu 視窗可見、未最小化、在目前虛擬桌面，且最近 3 秒沒人操作滑鼠鍵盤時；會短暫切到 MuMu 視窗並還原前景與游標）；否則改用雙指捏合。結果都以畫面地標倍率確認。

---

## 6. 連接實體手機

手機設定檔是 `devices.json` 的 `"poco-f6-usb"`，校準裝置為 POCO F6（1220×2712 直向）。

1. **手機設定**：開啟「開發人員選項 → USB 偵錯」；小米／POCO 若出現 `SecurityException` 或 `INJECT_EVENTS`，需另外開啟「USB 偵錯（安全性設定）」。遊戲語言為繁體中文；建議開勿擾／遊戲模式；全程接電（未供電且電量 ≤15% 會 `LOW_BATTERY` 停止）。
2. **連接電腦**：USB 連接並允許偵錯授權，`adb devices -l` 狀態為 `device`。只有一台時自動選用；多台用 `--serial`。選定後整個執行期間固定不換。USB 序號會檢查手機回報 USB 已連接。
3. **開始前**：解鎖、打開營地並**手動把鏡頭拉到最遠**（手機預設不自動縮放，要自動縮放請加 `--auto-zoom`）。遊戲須在前景、亮屏、未鎖定；程式不會自行喚醒或解鎖。
4. **啟動**（控制台的背景啟動固定使用模擬器，手機請用 start.cmd）：

```powershell
.\start.cmd --device phone
```

```powershell
.\start.cmd --device phone --serial 你的手機序號
```

```powershell
.\start.cmd --device phone --diagnose
```

5. 解析度不是 1220×2712 的手機需要額外校準（第 8 節）。

---

## 7. 啟動參數與日常操作

**控制台選項**：1 背景啟動（新循環）／2 背景啟動（接續上次）／3 暫停・繼續／4 正常停止／5 最近紀錄／L 即時紀錄／6 今日紀錄資料夾／7 彈窗與異常截圖資料夾／8 CMD使用說明／9 唯讀診斷／R 重新整理／0 離開。背景模式沒有視窗，關閉控制台不影響背景程式；主控台輸出在 `patrol_data/state/background_console.log`。

**start.cmd 參數**（原樣交給 `tools/sleep_cmd.py`）

| 參數 | 說明 |
| --- | --- |
| `--device mumu\|phone` | 操作目標（預設 mumu） |
| `--serial 序號` | 指定 ADB 序號（模擬器只允許設定檔中的主埠／備援埠） |
| `--diagnose` | 唯讀檢查裝置、前景與營地辨識，不送任何操作 |
| `--cycles N` | 完成 N 個三圈循環後停止 |
| `--resume` | 接續上次未完成的循環（預設每次啟動從新循環開始，保留歷史與出售額度） |
| `--auto-zoom` | 手機也自動雙指縮遠（模擬器每次啟動一定核對最遠視角） |
| `--social-now` | 測試用：第一次完成三圈回營時就執行好友研究 |
| `--pokemon-reload-now` | 啟動後經左下「寶可夢」頁面重新載入營地一次（實機尚未驗證） |
| `--pokemon-reload-auto` | 新循環開始且上一循環留有未確認掉落物時自動重新載入（預設關閉） |

**暫停與停止**：CMD 視窗按 P 暫停／繼續、Q 或 Ctrl+C 停止。建立 `patrol_data/control/PAUSE` 等同按 P（不會自行恢復），建立 `patrol_data/control/STOP` 為正常停止（控制台 3／4 即操作這兩個檔）。不經監督程序：`py -3.12 -u tools\sleep_cmd.py`。

**結束代碼**：0 正常結束／2 安全停止／3 要求 Reset／4 連續 Reset 達上限。

**紀錄位置**：`patrol_data/runs/日期/cmd-*/summary.txt`（每步結果與停止原因）、`.../screenshots/`、`patrol_data/runs/日期/supervisor-*/`、`patrol_data/state/supervisor_heartbeat.json`、`patrol_data/datasets/popups_and_events/intercepted_日期/`、`patrol_data/state/game_version.json`。舊紀錄不會自動刪除。

---

## 8. 自訂化調整

### 8.1 不同裝置的螢幕長寬比

所有辨識參數、紅框（`ACTION_RECT`）、禁點區與連點距離都以 POCO F6 的 **1220×2712** 直向畫面校準。其他裝置透過「虛擬畫面」換算：原生畫面先依寬度縮放到 1220 寬，再把「上方 HUD／遊戲世界／下方 HUD」三段分別貼到虛擬畫面；點擊時反算回原生座標。

`devices.json` 需要調整的欄位：

| 欄位 | 說明 |
| --- | --- |
| `screen_geometry` | 原生解析度 |
| `virtual_display.bands` | `[[虛擬起點, 虛擬終點, 來源起點], ...]`，來源起點為「寬度縮放到 1220 後」的列座標。作者 1440×3440：`[[143,590,78],[590,1937,663],[1937,2712,2228]]`。手機設定檔沒有此欄位，別的解析度的手機也可以加上 |
| `safe_zone_native` | 巡場拖曳、水平連點、滾輪游標必須落在此原生範圍（作者值 8／648／1432／2769，依 `safe_zone_20261130/圖片1.png` 資訊欄紅線內縮 8 px） |
| `multi_display`／`default_display` | 遊戲所在的 Android 顯示器 |

**計算來源起點**：

1. 取得原生截圖：`adb -s 序號 shell screencap -p /sdcard/shot.png`，再 `adb -s 序號 pull /sdcard/shot.png`。
2. 縮放到寬 1220，與 `patrol_data/datasets/user_20261121/` 內的 1220×2712 原圖比對同一個 HUD 元件（頂部「卡比獸」標題列、下方「選單」按鈕）的 y 座標。
3. 基準圖 y = Y、你的縮放截圖 y = Y′ → 該段來源起點 = 該段虛擬起點 + (Y′ − Y)。
4. 執行 `start.cmd --diagnose` 確認「營地 True」。HUD 在寬度縮放後需與基準圖同寬。

以下常數寫死了作者 1440×3440 模擬器的原生畫面配置，換成不同長寬比時需一併調整：

- `tools/sleep_vision.py`：`HIDDEN_NATIVE_BANDS`、`HIDDEN_DROP_BANDS`、`WORLD_BAND_SHIFT`、`NATIVE_HUD_TOP`、`NATIVE_HUD_BOXES`、`DITHER_ROWS`
- `tools/sleep_cmd.py`：`NATIVE_DROP_ROWS`
- `tools/sleep_zoom.py`：`STRIP_Y`、`STRIP_ROWS`、`STRIP_BAND`、`STRIP_CANDIDATE_Y`、`STRIP_BANDS`、`LOGIN_ZOOM_ELLIPSES`（依 `login_zoom_20261201/圖片1.png` 量測）
- `tools/sleep_hostzoom.py`：`render_rect()` 的長寬比 1440/3440
- `tools/sleep_events.py`：`notice_sheet_close()` 的比例、`TITLE_TAP_VIRTUAL`

設定檔名稱固定在 `tools/sleep_cmd.py` 的 `DEVICE_PROFILES`（mumu → `mumu-4`、phone → `poco-f6-usb`），最簡單的做法是直接修改這兩個設定檔的內容。

### 8.2 不同寶可夢的體型

幫手身體定位方式（`tools/sleep_vision.py`）：

1. **範本比對**：`patrol_data/datasets/cmd_vision/` 中 role 為 `helper` 的範本（赫拉克羅斯、快龍、壺壺、暴飛龍、夢幻、蜥蜴王），記錄身體點擊點 `point` 與外框 `box`；比對倍率 0.69～1.85，需相似度 ≥ 0.895、平均色差 ≤ 23。
2. **專用偵測**：壺壺（紅殼）、赫拉克羅斯（剪影）、暴飛龍（紅翼＋藍身）、夢幻（淡粉色身體）。
3. **其他寶可夢**：以氣泡為錨點，在氣泡尖端下方分割非地面身體（`_segment_bubble_body`），範圍為氣泡寬度的左右 2.6 倍、下方 5.2 倍，面積 180～14000 工作像素（工作解析度 488×1085），點身體最厚處；標籤為 `helper`。

**水平連點高度**（`SWEEP_PROFILES`，身體點下方的虛擬像素）：壺壺 150、赫拉克羅斯 190（寬 ±120）、暴飛龍 200、夢幻 290（右移 35）、快龍 330；未建立參數或以氣泡分割辨識的幫手用 185 與 250 兩列。`rows` 列高、`half` 半寬、`shift` 水平偏移，鍵值需與範本 `label` 相同。

**為新寶可夢客製化**：

1. 在 `SWEEP_PROFILES` 新增 `"標籤": {"rows": (列高,), "half": 半寬, "shift": 偏移}`，依該寶可夢幫忙後掉落物的實際位置量測。
2. 加入身體範本：裁切圖存成 `patrol_data/datasets/cmd_vision/<asset_id>.png`，並在 `calibration.json` 的 `records` 新增一筆（`asset_id`、role `"helper"`、`label`、`point`、`box`、`roi`、`sha256` 等，可參考既有紀錄）。程式會核對 sha256，不符會以「辨識樣本已變更」停止。
3. 顯示名稱可加在 `tools/sleep_events.py` 的 `HELPER_DISPLAY_NAMES`。

### 8.3 島嶼背景

- 島嶼判定使用 `images/Research Area/<島嶼>/` 的全景圖（白天／黃昏／夜晚 × 遠拍／近拍），清單在 `data/Research_Area_Panoramas.csv`。新增或替換後更新 CSV（含 sha256）並執行 `py -3.12 tools\build_island_db.py`。
- 島名對照固定在 `build_island_db.py` 的 `ISLAND_KEYS`（灰褐洞窟、琥褐溪谷、寶藍湖畔、黃金舊發電廠、萌綠之島、天青沙灘、白花雪原）。
- 背景時段依電腦時間：06:00～15:59 白天、16:00～17:59 黃昏、18:00～05:59 夜晚（沒有凌晨）。

### 8.4 辨識門檻

`sleep_vision.py` 開頭的常數（`BUBBLE_INK_OVERLAP`、`BUBBLE_INK_ERROR`、`DROP_SQDIFF_MAX`、`DROP_ERROR_MAX`、`DROP_CORR_MIN` 等）是以作者的歷史截圖調整的；放寬門檻可能增加誤點，請以實際截圖比較後再修改。

---

## 9. 已知使用限制與注意事項

1. **不同寶可夢體型不一，需要使用者自行客製化調整。** 目前只有部分幫手有身體範本與水平連點參數，其他寶可夢使用通用的氣泡下方分割與預設連點列，點擊位置與連點範圍可能不準確。
2. **完全躲在岩石後面、被畫成網點的掉落物目前無法辨識，只能依靠點擊「幫忙」後的水平連點來收集。**（程式內雖有實驗性的網點偵測 `DITHERED_DROPS`，但僅以少量樣本驗證，不能作為可靠的回收方式。）
3. **目前僅實測過「溪谷（琥褐溪谷）、湖畔（寶藍湖畔）、洞窟（灰褐洞窟）」**，其他島嶼（黃金舊發電廠、萌綠之島、天青沙灘、白花雪原）只用全景圖做過離線校準，尚未實測。溪谷的辨識是在 POCO F6 手機上校準的。
4. **每台裝置的螢幕長寬比不同，需要使用者自行調整設定**（`devices.json` 與第 8.1 節列出的常數）。
5. **部分遊戲背景顏色可能與特定寶可夢過於相近，導致影像識別可能出現遺漏**（地面與身體顏色接近時，身體分割或掉落物比對會失敗）。

其他注意事項：

- 僅支援 Windows；遊戲需為繁體中文介面。以遊戲 3.9.1 校準，改版後會自動接受新版本繼續執行，但畫面變動可能使辨識失效。
- 同一時間只能有一個自動化程序控制裝置。
- 程式不做睡眠測量、料理、購買、換隊、換島、帳號操作，也不修改裝置時區、Windows 電源設定或模擬器設定。
- Ctrl＋滾輪縮放會短暫切換到 MuMu 視窗；不希望被切換時可把 MuMu 視窗最小化（改用雙指）。
- 電腦睡眠或待命時程式無法運作；請接電，不要手動睡眠或闔上筆電。
- 執行中修改 `AGENTS.md` 會使程式安全停止（`RULES_CHANGED`）。
- 程式不會關閉或重開模擬器；模擬器卡死時請手動重開該實例後再啟動。
- 卡比獸評價提升的繁中結果卡片、經「寶可夢」頁面重新載入營地的流程尚未實機驗證。
- 9 小時以上的連續獨立運行是開發目標，尚未完成實機驗收。

---

## 10. 疑難排解

| 訊息 | 可能原因與處理方式 |
| --- | --- |
| `Runtime absent; use init` | 尚未建立狀態檔，執行第 4 節步驟 5 的 init 指令 |
| `RULES_CHANGED` | `AGENTS.md` 缺少、被修改或不完整（需有 SPEC_VERSION 0.3 與結尾標記）；執行中修改也會出現 |
| `ADB_NOT_FOUND` | 找不到 adb.exe，依第 4 節步驟 4 放置 |
| `DEVICE_UNAVAILABLE` | 沒有可用裝置或序號未連線。`MUMU_PORT_NOT_READY`＝埠未監聽；`ANDROID_BOOTING`＝尚未開機完成；`ADB_NOT_CONNECTED`＝connect 未成功；`unauthorized`＝需在裝置內允許偵錯 |
| `DEVICE_AMBIGUOUS` | 連了多台裝置，用 `--serial` 指定 |
| `DEVICE_MISMATCH` | 型號、android_id 或 vm_config.json 的 host_port 與設定檔不符，或序號不在模擬器允許清單 |
| `PORT_OWNER_UNKNOWN` | 無法確認備援埠的監聽程序，確認 `mumu_vm` 名稱 |
| `CAPTURE_INVALID` | 截圖尺寸與 `screen_geometry` 不符（解析度不對）或長時間黑畫面 |
| `DISPLAY_AMBIGUOUS`／`DISPLAY_UNAVAILABLE` | 找不到遊戲所在顯示器或觸控裝置；確認遊戲已開啟、檢查 `multi_display`／`default_display` |
| `OTHER_APP_FOREGROUND` | 遊戲不在前景；程式不搶前景，最多被動等 30 分鐘；模擬器桌面則自動開遊戲 |
| `SCREEN_OFF_OR_LOCKED` | 螢幕關閉或鎖定；程式不會喚醒或解鎖 |
| `KEEP_AWAKE_FAILED` | 沒有偵測到遊戲的保持亮屏狀態；確認遊戲在前景 |
| `ACCOUNT_MISMATCH` | 前景 Android 使用者不是 `android_user_or_profile`（預設 u0） |
| `LOW_BATTERY` | 手機未接電且電量 ≤15% |
| `SecurityException`／`INJECT_EVENTS` | 手機不允許模擬觸控；小米／POCO 開啟「USB 偵錯（安全性設定）」 |
| `UNSUPPORTED_CAMP_SCENE` | 地形尚未校準（例如鏡頭太近）；程式會先嘗試縮遠；島嶼不在資料庫時需新增全景圖 |
| `ZOOM_UNCONFIRMED` | 縮放後無法確認最遠視角；確認 MuMu 可寫入觸控裝置（Root）、視窗未被遮擋 |
| `Windows 繁體中文 OCR 無法讀取結果` | 未安裝 zh-TW OCR，或 `sleep_ocr.ps1` 被執行原則封鎖（ZIP 下載請先 Unblock-File） |
| `辨識樣本已變更` 等 | `patrol_data/datasets` 範本被修改或損壞（SHA-256 核對）；重新取得原檔或同步更新雜湊 |
| `LOCK_HELD`／另一個 Reset 監督程序已在執行 | 已有另一個自動化程序在跑；先用控制台停止或確認沒有殘留 python 程序 |
| `STATE_WRITE_FAILED` | 磁碟空間不足，清理 `patrol_data/runs` 舊紀錄 |
| `EXTERNAL_UPDATE_REQUIRED` | 跳到 Play 商店，手動更新遊戲後再啟動 |
| （自動暫停）Google 帳號提示 | 程式不會替你按，已建立 PAUSE 檔；處理後在控制台按 3 繼續 |
| `APP_RESTART_UNCONFIRMED` | 重開遊戲後仍未回前景；會自動續作，必要時交給 Reset |
| 連續 Reset 3 次後停止（代碼 4） | 看 `supervisor-*/supervisor.log` 與最後一個 `cmd-*/summary.txt` 的「完全暫停紀錄」 |
| 控制台啟動後沒反應 | 查看 `patrol_data/state/background_console.log`，或先用 `start.cmd` 前景執行看錯誤 |

回報問題時請附上 `summary.txt` 停止原因附近的內容（請先自行移除裝置序號等個人資訊）。
