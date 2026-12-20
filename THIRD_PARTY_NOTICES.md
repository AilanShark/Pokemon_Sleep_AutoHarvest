# THIRD_PARTY_NOTICES

本檔列出本資料夾使用或收錄的第三方軟體與素材。MIT 授權（見 [LICENSE](LICENSE)）只適用於本專案自行撰寫的程式碼、腳本與文件，不適用於下列第三方內容。
This file lists third-party software and material used by or included in this folder. The MIT License (see [LICENSE](LICENSE)) covers only the code, scripts and documents written for this project, not the third-party content below.

## 1. 遊戲素材 / Game material

Pokémon Sleep 的遊戲畫面、圖示、名稱與文字：
© Pokémon. © Nintendo / Creatures Inc. / GAME FREAK inc. Developed by SELECT BUTTON inc.
Pokémon、Pokémon Sleep 與相關名稱是任天堂、Creatures、GAME FREAK 的商標。本專案是非官方工具，與上述公司沒有任何關係，也沒有獲得其授權或認可。
Pokémon, Pokémon Sleep and related names are trademarks of Nintendo, Creatures and GAME FREAK. This project is unofficial and is not affiliated with, authorised or endorsed by these companies.

本資料夾收錄下列由遊戲畫面擷取或衍生的素材，只為了讓程式在使用者自己的裝置上辨識遊戲畫面。它們不適用 MIT 授權，權利屬於原權利人；請勿另作他用或單獨散布。若權利人要求移除，將立即移除。
The following material, captured from or derived from game screens, is included only so the program can recognise the game screen on the user's own device. It is not covered by the MIT License and remains the property of its owners; do not reuse or redistribute it separately. It will be removed promptly if a rights holder asks.

| 路徑 / Path | 內容 / Content |
|---|---|
| `images\Berries\`、`images\Ingredients\` | 樹果與食材圖示（掉落物比對範本、美味尾巴排除） / Berry and ingredient icons (drop templates, Slowpoke Tail exclusion) |
| `data\Berries.csv`、`data\Ingredients.csv` | 樹果與食材的名稱對照 / Berry and ingredient name tables |
| `patrol_data\datasets\cmd_vision\` | 營地介面、幫手、卡比獸、設施、氣泡的小型裁切範本與校準資料 / Small cropped templates and calibration for the camp HUD, helpers, Snorlax, facilities and bubbles |
| `patrol_data\datasets\island_db\` | 由島嶼畫面計算的數值特徵（不含圖片） / Numeric features computed from island screens (no images) |
| `patrol_data\datasets\bubbles\`、`popups_and_events\control_labels\`、`fullscreen_sale_20261203\templates\`、`fullscreen_20261203\`、`fs_v25a\` | 按鈕、提示視窗、頁面與文字的裁切範本 / Cropped templates of buttons, dialogs, pages and labels |
| `patrol_data\datasets\user_20261121\`、`fs_v25c\`、`fs_v26\target\`、`zoom_samples\`、`fullscreen_sale_20261203\`、`skill_bag_full_prompt\` | 程式校準與核對用的遊戲畫面截圖（多數由程式以 SHA-256 核對，不可修改） / Game screenshots used for calibration and checks (most are verified by SHA-256 and must not be edited) |
| `patrol_data\datasets\fs_v33o\` | 由兩張營地畫面計算的對位數值（不含圖片） / Registration values computed from two camp screens (no images) |
| `patrol_data\datasets\pokemon_reference\v35\runtime\` | 寶可夢外觀、輪廓與尺寸的數值參考資料（不含圖片）。由 Pokémon Sleep 3.10.0 應用程式內的角色素材計算而得（輪廓與色彩特徵、模型尺寸），並以 FullScreen 截圖校準；繁中與英文名稱取自 PokeAPI 的 `pokemon_species_names.csv`（BSD 3-Clause，見第 2 節；名稱本身屬原權利人） / Numeric reference data on Pokémon appearance, silhouettes and size (no images), computed from character assets inside the Pokémon Sleep 3.10.0 app (outline and colour features, model sizes) and calibrated against FullScreen screenshots; Traditional Chinese and English names come from PokeAPI's `pokemon_species_names.csv` (BSD 3-Clause, see section 2; the names belong to their owners) |
| `patrol_data\datasets\pokemon_reference\v35\events\` | 離線測試用的幫手技能事件標註 / Annotated helper skill events for offline tests |
| `tests\fixtures\`、`tests\v35\` 內的影像 / images in `tests\fixtures\`, `tests\v35\` | 離線回歸測試用的遊戲畫面 / Game screens for offline regression tests |

截圖都來自作者自己的帳號與裝置。收錄前已用文字辨識逐張掃描並人工檢視，含好友名稱、睡眠分數或睡眠時間等個人資料的畫面都沒有收錄。畫面上仍可能看到作者帳號的遊戲進度（例如卡比獸能量、研究階級、食材數量、夢之碎片數量），這些不足以識別個人。
All screenshots come from the author's own account and devices. Before inclusion every image was scanned with text recognition and reviewed by hand; screens showing friend names, sleep scores, sleep times or other personal data were not included. Game progress of the author's account (for example Snorlax energy, research rank, ingredient counts, Dream Shard balance) may still be visible; it does not identify a person.

本專案不收錄遊戲程式本體、遊戲資料檔或任何破解、修改遊戲的內容。
This project contains no game executable, game data files, or anything that cracks or modifies the game.

## 2. PokeAPI 資料 / PokeAPI data

`patrol_data\datasets\pokemon_reference\v35\runtime\` 內的寶可夢名稱取自 PokeAPI（https://github.com/PokeAPI/pokeapi ）的 `data/v2/csv/pokemon_species_names.csv`，依其 BSD 3-Clause 授權使用。PokeAPI 的授權條款如下。
The Pokémon names in `patrol_data\datasets\pokemon_reference\v35\runtime\` come from PokeAPI's `data/v2/csv/pokemon_species_names.csv` and are used under its BSD 3-Clause license, reproduced below.

```text
Copyright (c) © 2013–2023 Paul Hallett and PokéAPI contributors (https://github.com/PokeAPI/pokeapi#contributing).
Pokémon and Pokémon character names are trademarks of Nintendo.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## 3. Python 套件 / Python packages

以下套件不隨本專案散布，由使用者以 `pip install -r requirements.txt` 自行安裝，各依其授權條款使用。
These packages are not distributed with this project; users install them with `pip install -r requirements.txt`, under their own licenses.

| 套件 / Package | 授權 / License | 網站 / Website |
|---|---|---|
| opencv-python | Apache License 2.0（OpenCV 本體 Apache 2.0） | https://github.com/opencv/opencv-python |
| numpy | BSD 3-Clause License（含部分其他寬鬆授權的元件） | https://numpy.org/ |
| Pillow | MIT-CMU License（HPND） | https://python-pillow.org/ |

## 4. 其他軟體 / Other software

本專案不收錄、也不修改下列軟體；使用者需自行取得並遵守其授權。
This project neither includes nor modifies the following software; users obtain it themselves under its own license.

| 軟體 / Software | 說明 / Notes |
|---|---|
| Python 3.12 | Python Software Foundation License |
| Android Debug Bridge（adb） | Android SDK Platform-Tools，或 MuMu 內附 / or bundled with MuMu |
| MuMu Player | NetEase；本專案只透過 ADB 連線 / used only through ADB |
| Windows PowerShell、Windows OCR（Windows.Media.Ocr） | Microsoft Windows 內建元件 / built into Microsoft Windows |
