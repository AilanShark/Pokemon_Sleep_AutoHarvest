# Pokémon Sleep AutoHarvest (FullScreen landscape edition)

[繁體中文](README.md)

Automates Pokémon Sleep running in the MuMu emulator on Windows, through ADB. It patrols the camp, taps helping and candy bubbles, collects berries and ingredients, and handles a full ingredient bag, Research with friends (社群研究), Snorlax rank-ups and common error dialogs. It runs without an AI agent or a separate scheduler.

> This is an unofficial tool made by an individual. It is not affiliated with, endorsed by, or a partner of Nintendo, Creatures, GAME FREAK, The Pokémon Company or SELECT BUTTON. Using automation may violate the game's terms of service. Use it at your own risk.

## Scope

This guide covers **v1.0.0 of the landscape edition** in `fullscreen/` (program baseline `v35e06`). The portrait edition has a separate [portrait branch](https://github.com/AilanShark/Pokemon_Sleep_AutoHarvest/tree/portrait). Do not mix scripts, configuration or logs across editions.

## Features

- Vertical patrol: calibrates the camera for the current camp and checks the map edges; runs four laps per cycle and starts the next cycle automatically.
- Helping, candy and drops: Identifies which helper owns a bubble and taps the helper rather than the bubble itself. After a help it collects with two horizontal rows of verified taps, then checks fresh frames for leftover drops. After a main skill moves the view, it waits and repositions first. Candy bubbles do not trigger the two rows. It defers obscured or uncertain targets rather than tapping blindly.
- Ingredient bag: Sells only when a full or over-capacity bag blocks pickup, or a clear prompt says the bag blocked a main skill. Reads capacity as X/Y rather than assuming 800. Each sale is 11 units, excludes Slowpoke Tail, and checks quantity and the difference in holdings. Unclear transactions are reconciled rather than resent.
- Research with friends: Due daily at 00, 04, 08, 12, 16 and 20 Taiwan time. Processes the latest due slot when safe, collects existing rewards, and does not manage friends or claim a recorded receipt twice. It can close a verified list of Ingredient Ticket S rewards already received; it never spends a ticket.
- Recovery: handles known notices, connection errors, Snorlax rank-ups and game crashes. The supervisor uses a 30-second cooldown for ordinary program errors or hangs, a fixed 120-second no-input wait for suspected manual input, and 60/120/180-second backoff for safety or fingerprint rechecks. Individual stages still have retry limits. User pauses and stops are not overridden.
- Safety: uses only the MuMu instance selected during setup. It checks fresh frames and excluded areas before touching the game. Only one copy may control the emulator on a PC.
- Console: the main screen shows only the current status; press D to open a separate details window (PIDs, device, version, patrol progress, recent sale, research, and more).

### Camp patrol

- **Four laps per cycle, with vertical movement only.** A lap starts and ends at the camp centre: centre → top edge → centre → bottom edge → centre. Viewed from the top edge, the repeating path is top → centre → bottom → centre → top. Initial positioning does not count as a lap. A lap counts only after returning to the centre and verifying that stop.
- **Zoom is calibrated for the current camp; it is not always set to the widest view.** The patrol uses a verified anti-rebound zoom where applicable. Otherwise it confirms the default camera or establishes a usable local view from current frames. If a skill changes the zoom or the camera springs back, the patrol waits for a stable view and repositions before continuing. Unverified edges do not count toward a lap.
- **For example:** In the tested setup, Greengrass Isle can be patrolled vertically at its default zoom without routine zoom changes. Taupe Hollow can use an anti-rebound zoom when matching calibration is available.

**Island testing:** The landscape edition has been tested live on Greengrass Isle. The package includes recognition assets for other islands, but an asset or an offline recognition check does not establish that landscape patrol, collection and camera calibration all passed live testing on that island.

See [AGENTS.md](AGENTS.md) for operating and safety rules (Traditional Chinese) and the [landscape patrol implementation](tools/sleep_station_route.py) for the station route and lap counting.

## Requirements

| Item | Requirement |
|---|---|
| OS | Windows 10 or Windows 11 (developed and verified on Windows 11) |
| PowerShell | Windows PowerShell 5.1 (built into Windows) |
| Python | Python 3.12 with the py launcher |
| Python packages | opencv-python, numpy, Pillow (see `requirements.txt`) |
| Text recognition | Windows OCR for Traditional Chinese (Settings → Time & language → Language & region → Chinese (Taiwan) → Optical character recognition) |
| Emulator | MuMu Player with Root and ADB enabled; the game on a 16:10 landscape game display |
| Game | Pokémon Sleep with the Traditional Chinese interface (verified on 3.10.0) |
| ADB | MuMu's bundled adb.exe or Android platform-tools (not included) |

Other emulators, phones, other game languages and other aspect ratios are not verified; the start-up checks may refuse to run.

## Download and install

1. Download the project: use the [landscape-only v1.0.0 ZIP](https://github.com/AilanShark/Pokemon_Sleep_AutoHarvest/releases/tag/fullscreen-v1.0.0). If you use GitHub’s **Code → Download ZIP**, use only the `fullscreen/` folder after extraction (for example, move it to `D:\PMSleep\fullscreen`). The repository root is the portrait edition.
2. Install Python 3.12 (tick "Add python.exe to PATH" and keep the py launcher).
3. In Windows Settings, add the "Chinese (Taiwan)" language and install "Optical character recognition".
4. Open MuMu, enable Root and ADB, install Pokémon Sleep and sign in.

Step-by-step instructions: [docs/USER_GUIDE.en.md](docs/USER_GUIDE.en.md).

## First start

1. In the `fullscreen` folder, Shift + right-click an empty area, choose "Open in Terminal", and run:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   Setup reads the MuMu instance you select and writes this folder's configuration and initial state. It can connect an unconnected ADB port with your approval. It does not launch or touch the game. `--check` only checks the environment and existing setup.
2. Create shortcuts (double-click them afterwards):

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\make_shortcuts.ps1
   ```

3. Open the game in the emulator and stay on the camp screen. Double-click "開啟控制台" (Open console) and choose **1** to start in the background.

Use **D** for details, **L** for the live log, **3** to pause/resume, and **4** to stop normally. Stop first, then choose **S** to change the device or rerun setup.

## Documents

- [docs/USER_GUIDE.en.md](docs/USER_GUIDE.en.md): install, ADB, first-run setup, console, status meanings, features, troubleshooting, testing on another PC.
- [SKILL.en.md](SKILL.en.md) ([繁體中文](SKILL.md)): program description for AI agents.
- [AGENTS.md](AGENTS.md): operating and development rules (Traditional Chinese).
- [CHANGELOG.md](CHANGELOG.md): version history.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): third-party packages and game material notices.

## License

The code and documents in this folder are licensed under the [MIT License](LICENSE) (Copyright (c) 2026 AilanShark).

The game screenshots, icons and names in `images\`, `data\` and `patrol_data\datasets\` belong to their rights holders. They are not covered by the MIT License and are provided only so the program can recognise the game screen. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Known limitations

- Verified only on MuMu, 16:10 landscape and the Traditional Chinese interface. A game update may require recalibration of screens or samples.
- The anti-rebound zoom requires a compatible calibration. If the camera or an edge cannot be verified, the patrol does not force movement or count a lap.
- One emulator at a time; you cannot run two copies of this program on the same PC.
- No automatic cooking, team or island changes, daily gifts, item use, spending, sleep tracking or sleep research. These remain manual.
- Long continuous runs need to be verified in your own environment.
