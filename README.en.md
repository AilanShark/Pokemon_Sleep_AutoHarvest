# Pokémon Sleep AutoHarvest (FullScreen landscape edition)

[繁體中文](README.md)

Automates Pokémon Sleep running in the MuMu emulator on Windows, through ADB. It patrols the camp, taps helping and candy bubbles, collects berries and ingredients, and handles a full ingredient bag, Research with friends (社群研究), Snorlax rank-ups and common error dialogs.

> This is an unofficial tool made by an individual. It is not affiliated with, endorsed by, or a partner of Nintendo, Creatures, GAME FREAK, The Pokémon Company or SELECT BUTTON. Using automation may violate the game's terms of service. Use it at your own risk.

## How it differs from the portrait edition

This `fullscreen/` folder is a separate edition that sits next to the "portrait window" edition at the repository root. The two do not depend on each other.

| Item | Portrait edition (repository root) | FullScreen edition (this folder) |
|---|---|---|
| Game screen | MuMu portrait window (1440×3440) or a phone | MuMu game display, 16:10 landscape full screen |
| Patrol | 3 laps per cycle: up, right, down, left | Vertical only, 4 laps per cycle |
| Setup | Edit `devices.json` by hand, run `patrol_guard.py init` | First-run setup wizard detects and writes the settings |
| Launch | `start.cmd`, `控制台.cmd` | `控制台.ps1` (console), `start.ps1` |
| Supervision and recovery | At most 3 consecutive Resets | Program errors resume after a fixed 30 s; the supervisor restarts without a count limit |
| Research with friends | Once after 3 hours of patrol per launch | Fixed slots at 00, 04, 08, 12, 16, 20 Taiwan time |
| Ingredient sale | After a full inventory check, 11 items once per full-bag event | 11 items each time collection is blocked; supports over-capacity `X/Y` |
| Console | One screen with all information | Main screen shows only the status; details open in a separate window |

## Features

- Vertical patrol: finds the game display, checks the default camera and the map edges, runs 4 laps per cycle and starts the next cycle automatically.
- Helping and candy bubbles: confirms which helper owns a bubble, then taps the helper's body. After a help, it taps two horizontal rows under the helper to collect drops; after a main skill it waits for the screen to settle and taps again.
- Drops: after the rows, it finds and taps the remaining berries and ingredients one by one.
- Ingredient bag: when ingredients can no longer be collected, or a main skill is blocked by a full bag, it sells 11 of the ingredient you hold the most of that is not Slowpoke Tail. A transaction journal prevents duplicate sales; an unclear result is audited, never resent.
- Research with friends: claims existing rewards at fixed time slots.
- Known events: Snorlax rank-up, info dialogs, connection errors, back-to-title errors (including the 001100 login-conflict guard), and relaunching the game after a crash or freeze.
- Safety: on suspected manual input it stops touching for a fixed 120 seconds; a P pause never resumes by itself; only one automation program may control the emulator on a PC.
- Console: the main screen shows only the current status; press D to open a separate details window (PIDs, device, version, patrol progress, recent sale, research, and more).

The full behaviour rules are in [AGENTS.md](AGENTS.md) (Traditional Chinese).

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

1. Download the project: on the GitHub repository page choose **Code → Download ZIP** and use the `fullscreen` folder inside (you can move it anywhere, for example `D:\PMSleep\fullscreen`). If the Releases page offers a FullScreen-only ZIP, you can download that instead.
2. Install Python 3.12 (tick "Add python.exe to PATH" and keep the py launcher).
3. In Windows Settings, add the "Chinese (Taiwan)" language and install "Optical character recognition".
4. Open MuMu, enable Root and ADB, install Pokémon Sleep and sign in.

Step-by-step instructions: [docs/USER_GUIDE.en.md](docs/USER_GUIDE.en.md).

## First start

1. In the `fullscreen` folder, Shift + right-click an empty area, choose "Open in Terminal", and run:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   The setup wizard checks Python, the packages and OCR, finds adb.exe, lists the available emulators for you to choose from, and writes `patrol_data\config\devices.json`. It only reads from the device; it never taps the game.
2. Create shortcuts (double-click them afterwards):

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\make_shortcuts.ps1
   ```

3. Open the game in the emulator and stay on the camp screen. Double-click "開啟控制台" (Open console) and choose **1** to start in the background.

Choose **D** for details, **3** to pause or resume, **4** to stop normally.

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
- Some camera calibration (the anti-rebound target camera) applies only to a specific environment; elsewhere the program uses the default camera automatically.
- One emulator at a time; you cannot run two copies of this program on the same PC.
- No automatic cooking, team building, daily gifts or sleep features.
- Long continuous runs need to be verified in your own environment.
